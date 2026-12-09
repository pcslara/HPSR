#!/usr/bin/env python3
import argparse
import inspect
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

parser = argparse.ArgumentParser(description="Benchmark comparativo justo: HSR (C++) vs PySR (Julia)")
parser.add_argument("--hsr-bin", default="./bench_hsr", help="Caminho para o binario C++ compilado")
parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2),
                    help="Numero de threads para OpenMP (HSR) e Julia (PySR)")
parser.add_argument("--samples", type=int, default=10000, help="Numero de amostras de treino")
parser.add_argument("--test-samples", type=int, default=200, help="Numero de amostras de teste")
parser.add_argument("--case", type=int, default=0, help="0=todos, 1..3=benchmark especifico")
parser.add_argument("--seed", type=int, default=42, help="Semente base do gerador de dados")
parser.add_argument("--hsr-pop", type=int, default=120, help="Populacao do HSR")
parser.add_argument("--hsr-gens", type=int, default=250, help="Max geracoes do HSR")
parser.add_argument("--hsr-patience", type=int, default=40, help="Early stopping do HSR (0=off)")
parser.add_argument("--hsr-lbfgs-iter", type=int, default=40, help="Iteracoes L-BFGS por individuo")
parser.add_argument("--hsr-parsimony", type=float, default=1.5, help="Peso de parcimonia (BIC) do HSR")
parser.add_argument("--hsr-modes", default="avx2",
                    help="Lista separada por virgula: interp,jit,sse2,avx2-nofma,avx2,avx512")
parser.add_argument("--cmd-timeout", type=float, default=180.0,
                    help="Timeout (s) de seguranca por execucao do HSR (0=sem limite)")
parser.add_argument("--pysr-iters", type=int, default=1000,
                    help="niterations do PySR (usado quando --fair-budget esta desligado)")
parser.add_argument("--pysr-timeout", type=float, default=0.0,
                    help="Se >0, fixa timeout_in_seconds interno do PySR")
parser.add_argument("--fair-budget", action="store_true",
                    help="Usa o tempo real do primeiro modo HSR como orcamento de tempo do PySR")
parser.add_argument("--turbo", action="store_true", help="Ativa LoopVectorization (turbo=True) no PySR")
parser.add_argument("--no-bumper", action="store_true", help="Desativa bumper=True no PySR")
parser.add_argument("--pysr-select", choices=["bic", "best", "accuracy"], default="bic",
                    help="Como escolher a formula final do PySR (bic=mesmo criterio do HSR)")
parser.add_argument("--skip-pysr", action="store_true", help="Pula PySR")
args = parser.parse_args()

os.environ["OMP_NUM_THREADS"] = str(args.threads)
os.environ["JULIA_NUM_THREADS"] = str(args.threads)

import numpy as np

if not args.skip_pysr:
    try:
        from pysr import PySRRegressor
    except ImportError:
        print("PySR nao instalado. Instale com: pip install pysr", file=sys.stderr)
        sys.exit(1)


@dataclass
class BenchmarkCase:
    name: str
    true_formula: str
    var_names: List[str]
    ops: List[str]
    train_ranges: List[Tuple[float, float]]
    extrap_ranges: List[Tuple[float, float]]
    noise_level: float
    fn: Callable[[np.ndarray], np.ndarray]


@dataclass
class RunResult:
    engine: str
    time_s: float
    complexity: int
    train_mse: float
    interp_mse: float
    interp_r2: float
    extrap_mse: float
    extrap_r2: float
    formula: str
    timed_out: bool = False


def generate_split(rng: np.random.Generator, ranges, n_samples, fn, noise_level):
    cols = [rng.uniform(lo, hi, size=n_samples) for (lo, hi) in ranges]
    X = np.column_stack(cols)
    y_clean = fn(X)
    if noise_level > 0.0:
        sigma = noise_level * np.std(y_clean)
        noise = rng.normal(0.0, sigma, size=n_samples)
        y_noisy = y_clean + noise
        noise_var = float(np.mean(noise ** 2))
    else:
        y_noisy = y_clean.copy()
        noise_var = 0.0
    return X, y_clean, y_noisy, noise_var


def save_csv(path: Path, var_names: List[str], X: np.ndarray, y: np.ndarray):
    header = ",".join(var_names + ["y"])
    data = np.column_stack([X, y])
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.15g")


def eval_predictions(y_pred: np.ndarray, y_true: np.ndarray):
    if not np.all(np.isfinite(y_pred)):
        return float("inf"), float("-inf")
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum(err ** 2))
    r2 = 1.0 - sse / sst if sst > 1e-15 else 1.0
    return mse, r2


def mode_to_hsr_args(mode_key: str) -> Tuple[str, List[str]]:
    k = mode_key.strip().lower()
    if k in ("interp", "no-jit", "nojit", "ast"):
        return "HSR (Interp)", ["--no-jit"]
    if k in ("jit", "auto", "jit-fused"):
        return "HSR (JIT Auto)", ["--jit", "--simd", "auto"]
    if k == "sse2":
        return "HSR (SSE2)", ["--jit", "--simd", "sse2", "--no-fma"]
    if k in ("avx2-nofma", "avx2_nofma"):
        return "HSR (AVX2 noFMA)", ["--jit", "--simd", "avx2", "--no-fma"]
    if k in ("avx2", "avx2-fma", "avx2_fma"):
        return "HSR (AVX2+FMA)", ["--jit", "--simd", "avx2"]
    if k in ("avx512", "avx512-fma", "avx512_fma"):
        return "HSR (AVX512+FMA)", ["--jit", "--simd", "avx512"]
    raise ValueError(f"Modo HSR desconhecido: '{mode_key}'")


def run_hsr(binary: str, train_csv: Path, interp_csv: Path, extrap_csv: Path,
            ops: List[str], mode_key: str) -> Optional[RunResult]:
    label, extra_flags = mode_to_hsr_args(mode_key)
    cmd = [
        binary,
        str(train_csv),
        str(interp_csv),
        str(extrap_csv),
        ",".join(ops),
        *extra_flags,
        "--pop", str(args.hsr_pop),
        "--gens", str(args.hsr_gens),
        "--patience", str(args.hsr_patience),
        "--lbfgs-iter", str(args.hsr_lbfgs_iter),
        "--parsimony", str(args.hsr_parsimony),
        "--machine",
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)

    timeout = args.cmd_timeout if args.cmd_timeout > 0 else None
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                              timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        print(f"  [AVISO] {label} excedeu {args.cmd_timeout:.1f}s (pulado).", flush=True)
        return RunResult(label, elapsed, -1, float("nan"), float("nan"),
                         float("nan"), float("nan"), float("nan"), "<TIMEOUT>", timed_out=True)

    if proc.returncode != 0:
        if "nao suporta" in proc.stderr or "nao suporta" in proc.stdout:
            print(f"  [INFO] {label} nao suportado nesta CPU (pulado).", flush=True)
            return None
        raise RuntimeError(f"HSR falhou ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")

    line = next((l for l in proc.stdout.splitlines() if l.startswith("MACHINE|")), None)
    if line is None:
        raise RuntimeError(f"Saida MACHINE nao encontrada:\n{proc.stdout}")

    parts = line.split("|", 10)
    return RunResult(
        engine=label,
        time_s=float(parts[1]),
        complexity=int(parts[2]),
        train_mse=float(parts[5]),
        interp_mse=float(parts[6]),
        interp_r2=float(parts[7]),
        extrap_mse=float(parts[8]),
        extrap_r2=float(parts[9]),
        formula=parts[10].strip(),
    )


def build_pysr_model(ops: List[str], niterations: int, n_samples: int,
                     populations: int = 15, population_size: int = 33,
                     maxsize: int = 18, timeout_s: Optional[float] = None):
    sig = inspect.signature(PySRRegressor.__init__).parameters
    use_batching = n_samples > 512
    kwargs = dict(
        niterations=niterations,
        binary_operators=ops,
        unary_operators=[],
        maxsize=maxsize,
        populations=populations,
        population_size=population_size,
        model_selection="best" if args.pysr_select == "bic" else args.pysr_select,
        batching=use_batching,
        batch_size=min(n_samples, 256) if use_batching else n_samples,
        verbosity=0,
        progress=False,
    )
    if "tournament_selection_n" in sig:
        kwargs["tournament_selection_n"] = min(10, max(2, population_size - 1))
    if "parallelism" in sig:
        kwargs["parallelism"] = "multithreading"
    elif "multithreading" in sig:
        kwargs["multithreading"] = True
    if "procs" in sig:
        kwargs["procs"] = args.threads
    if "temp_equation_file" in sig:
        kwargs["temp_equation_file"] = True
    if "turbo" in sig and args.turbo:
        kwargs["turbo"] = True
    if "bumper" in sig and not args.no_bumper:
        kwargs["bumper"] = True
    if timeout_s is not None and timeout_s > 0:
        if "timeout_in_seconds" in sig:
            kwargs["timeout_in_seconds"] = timeout_s
        if "max_walltime" in sig:
            kwargs["max_walltime"] = timeout_s
    return PySRRegressor(**kwargs)


def select_pysr_candidate(model, X_tr, y_tr, n_samples: int):
    eqs = getattr(model, "equations_", None)
    if args.pysr_select == "bic" and eqs is not None and len(eqs) > 0:
        n = float(max(n_samples, 2))
        log_n = math.log(n)
        best_idx = None
        best_bic = float("inf")
        for idx, row in eqs.iterrows():
            loss = float(row["loss"])
            comp = float(row["complexity"])
            if not math.isfinite(loss) or loss <= 0.0:
                continue
            bic = n * math.log(max(loss, 1e-16)) + args.hsr_parsimony * comp * log_n
            if bic < best_bic:
                best_bic = bic
                best_idx = idx
        if best_idx is not None:
            row = eqs.loc[best_idx]
            try:
                formula = str(model.sympy(best_idx))
            except Exception:
                formula = str(row["equation"])
            y_pred = model.predict(X_tr, index=best_idx)
            return int(row["complexity"]), formula, y_pred, model

    row = model.get_best()
    try:
        formula = str(model.sympy())
    except Exception:
        formula = str(row["equation"])
    return int(row["complexity"]), formula, model.predict(X_tr), model


def warmup_pysr():
    print("Aquecendo Julia/PySR (fora do cronometro)...", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    X_w = rng.uniform(-1.0, 1.0, size=(32, 2))
    y_w = 2.0 * X_w[:, 0] + X_w[:, 1]
    model = build_pysr_model(["+", "-", "*", "/"], niterations=1, n_samples=32,
                             populations=2, population_size=33, timeout_s=None)
    model.fit(X_w, y_w, variable_names=["x0", "x1"])
    print(f"Warmup concluido em {time.perf_counter() - t0:.2f}s.\n", flush=True)


def run_pysr(bc: BenchmarkCase, X_tr, y_tr, X_in, y_in, X_ex, y_ex,
             budget_s: Optional[float]) -> RunResult:
    effective_timeout = budget_s if budget_s is not None else (
        args.pysr_timeout if args.pysr_timeout > 0 else None
    )
    iters = 100000 if (effective_timeout is not None and effective_timeout > 0) else args.pysr_iters

    model = build_pysr_model(bc.ops, niterations=iters, n_samples=len(y_tr),
                             timeout_s=effective_timeout)

    t0 = time.perf_counter()
    model.fit(X_tr, y_tr, variable_names=bc.var_names)
    elapsed = time.perf_counter() - t0

    complexity, formula, pred_tr, chosen_model = select_pysr_candidate(
        model, X_tr, y_tr, len(y_tr)
    )
    train_mse, _ = eval_predictions(pred_tr, y_tr)

    # Se selecionou por BIC, usa o mesmo indice na predicao de interp/extrap
    if args.pysr_select == "bic" and hasattr(model, "equations_") and len(model.equations_) > 0:
        n = float(max(len(y_tr), 2))
        log_n = math.log(n)
        best_idx = None
        best_bic = float("inf")
        for idx, row in model.equations_.iterrows():
            loss = float(row["loss"])
            comp = float(row["complexity"])
            if not math.isfinite(loss) or loss <= 0.0:
                continue
            bic = n * math.log(max(loss, 1e-16)) + args.hsr_parsimony * comp * log_n
            if bic < best_bic:
                best_bic = bic
                best_idx = idx
        if best_idx is not None:
            interp_mse, interp_r2 = eval_predictions(chosen_model.predict(X_in, index=best_idx), y_in)
            extrap_mse, extrap_r2 = eval_predictions(chosen_model.predict(X_ex, index=best_idx), y_ex)
        else:
            interp_mse, interp_r2 = eval_predictions(chosen_model.predict(X_in), y_in)
            extrap_mse, extrap_r2 = eval_predictions(chosen_model.predict(X_ex), y_ex)
    else:
        interp_mse, interp_r2 = eval_predictions(chosen_model.predict(X_in), y_in)
        extrap_mse, extrap_r2 = eval_predictions(chosen_model.predict(X_ex), y_ex)

    tag = f"PySR ({args.pysr_select.upper()})"
    return RunResult(
        engine=tag,
        time_s=elapsed,
        complexity=complexity,
        train_mse=train_mse,
        interp_mse=interp_mse,
        interp_r2=interp_r2,
        extrap_mse=extrap_mse,
        extrap_r2=extrap_r2,
        formula=formula,
    )


def print_table(results: List[RunResult]):
    header = (
        f"{'Motor':<18} | {'Tempo(s)':>8} | {'Nos':>4} | "
        f"{'MSE Treino':>11} | {'MSE Interp':>11} | {'R2 Interp':>9} | {'R2 Extrap':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.engine:<18} | {r.time_s:>8.2f} | {r.complexity:>4d} | "
            f"{r.train_mse:>11.3e} | {r.interp_mse:>11.3e} | "
            f"{r.interp_r2:>9.5f} | {r.extrap_r2:>9.5f}"
        )
    print("\nFormulas descobertas:")
    for r in results:
        print(f"  - {r.engine:<17}: {r.formula}")
    print()


def main():
    suite = [
        BenchmarkCase(
            name="1 - Polinomio 2D + variavel distratora (x2)",
            true_formula="2.5*x0^2 - 1.4*x0*x1 + 0.75*x1 + 3.2   (x2 irrelevante)",
            var_names=["x0", "x1", "x2"],
            ops=["+", "-", "*"],
            train_ranges=[(-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)],
            extrap_ranges=[(3.0, 6.0), (3.0, 6.0), (-5.0, 5.0)],
            noise_level=0.02,
            fn=lambda X: 2.5 * X[:, 0] ** 2 - 1.4 * X[:, 0] * X[:, 1] + 0.75 * X[:, 1] + 3.2,
        ),
        BenchmarkCase(
            name="2 - Adicao Relativistica de Velocidades (racional)",
            true_formula="(x0 + x1) / (1 + 0.25*x0*x1)",
            var_names=["x0", "x1"],
            ops=["+", "-", "*", "/"],
            train_ranges=[(-1.5, 1.5), (-1.5, 1.5)],
            extrap_ranges=[(1.5, 3.0), (1.5, 3.0)],
            noise_level=0.01,
            fn=lambda X: (X[:, 0] + X[:, 1]) / (1.0 + 0.25 * X[:, 0] * X[:, 1]),
        ),
        BenchmarkCase(
            name="3 - Lei de Potencia Inversa 3D (Gravitacao / Coulomb)",
            true_formula="1.85 * x0 * x1 / (x2^2)",
            var_names=["x0", "x1", "x2"],
            ops=["+", "-", "*", "/"],
            train_ranges=[(1.0, 5.0), (1.0, 5.0), (1.5, 4.5)],
            extrap_ranges=[(5.0, 8.0), (5.0, 8.0), (1.0, 2.0)],
            noise_level=0.01,
            fn=lambda X: 1.85 * X[:, 0] * X[:, 1] / (X[:, 2] ** 2),
        ),
    ]

    requested_modes = [m.strip() for m in args.hsr_modes.split(",") if m.strip()]
    for m in requested_modes:
        mode_to_hsr_args(m)

    if requested_modes and not Path(args.hsr_bin).is_file():
        print(
            f"Binario '{args.hsr_bin}' nao encontrado. Compile antes:\n"
            f"  g++ -O3 -march=native -fopenmp bench.cc -o bench_hsr",
            file=sys.stderr,
        )
        sys.exit(1)

    print(
        f"Config: threads={args.threads} | samples={args.samples} | fair_budget={args.fair_budget} | "
        f"HSR(modes={','.join(requested_modes)}, pop={args.hsr_pop}, gens={args.hsr_gens}, "
        f"pat={args.hsr_patience}, lbfgs={args.hsr_lbfgs_iter}) | "
        f"PySR(skip={args.skip_pysr}, turbo={args.turbo}, bumper={not args.no_bumper}, sel={args.pysr_select})\n",
        flush=True,
    )

    if not args.skip_pysr:
        warmup_pysr()

    selected = suite if args.case == 0 else [suite[args.case - 1]]

    with tempfile.TemporaryDirectory(prefix="sr_bench_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, bc in enumerate(selected, start=1):
            rng = np.random.default_rng(args.seed + idx)
            X_tr, _, y_tr, noise_var = generate_split(
                rng, bc.train_ranges, args.samples, bc.fn, bc.noise_level
            )
            X_in, y_in, _, _ = generate_split(
                rng, bc.train_ranges, args.test_samples, bc.fn, 0.0
            )
            X_ex, y_ex, _, _ = generate_split(
                rng, bc.extrap_ranges, args.test_samples, bc.fn, 0.0
            )

            train_csv = tmp / f"case{idx}_train.csv"
            interp_csv = tmp / f"case{idx}_interp.csv"
            extrap_csv = tmp / f"case{idx}_extrap.csv"
            save_csv(train_csv, bc.var_names, X_tr, y_tr)
            save_csv(interp_csv, bc.var_names, X_in, y_in)
            save_csv(extrap_csv, bc.var_names, X_ex, y_ex)

            print("=" * 90, flush=True)
            print(f"Benchmark    : {bc.name}", flush=True)
            print(f"Formula real : {bc.true_formula}", flush=True)
            print(f"Piso MSE     : ~{noise_var:.3e} (n={args.samples}, ruido={bc.noise_level*100:.1f}%)\n", flush=True)

            results: List[RunResult] = []
            hsr_budget: Optional[float] = None

            for m in requested_modes:
                res = run_hsr(args.hsr_bin, train_csv, interp_csv, extrap_csv, bc.ops, m)
                if res is not None:
                    results.append(res)
                    if hsr_budget is None and not res.timed_out:
                        hsr_budget = res.time_s

            if not args.skip_pysr:
                results.append(run_pysr(bc, X_tr, y_tr, X_in, y_in, X_ex, y_ex, hsr_budget))

            print_table(results)


if __name__ == "__main__":
    main()
