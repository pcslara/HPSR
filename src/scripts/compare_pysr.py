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
from typing import Callable, Dict, List, Optional, Tuple

ALL_17_OPS: List[str] = [
    "+", "-", "*", "/", "^",
    "neg", "abs", "square", "cube", "sqrt", "inv", "relu",
    "exp", "log", "sin", "cos", "tanh",
]

parser = argparse.ArgumentParser(
    description="Benchmark comparativo justo: HPSR (JIT, 17 ops) vs PySR"
)
parser.add_argument(
    "--hsr-bin",
    default="./hpsr_bench",
    help="Caminho para o binario C++ compilado do HPSR",
)
parser.add_argument(
    "--threads",
    type=int,
    default=max(1, (os.cpu_count() or 4) // 2),
    help="Numero de threads para OpenMP (HPSR) e Julia (PySR)",
)
parser.add_argument("--samples", type=int, default=10000, help="Numero de amostras de treino")
parser.add_argument("--test-samples", type=int, default=500, help="Numero de amostras de teste")
parser.add_argument(
    "--case",
    type=int,
    default=0,
    help="0=todos, 1..4=benchmark especifico",
)
parser.add_argument("--seed", type=int, default=42, help="Semente base do gerador de dados")
parser.add_argument("--hsr-pop", type=int, default=120, help="Populacao do HPSR")
parser.add_argument("--hsr-gens", type=int, default=50, help="Max geracoes do HPSR")
parser.add_argument("--hsr-patience", type=int, default=20, help="Early stopping do HPSR (0=off)")
parser.add_argument("--hsr-lbfgs-iter", type=int, default=40, help="Iteracoes L-BFGS por individuo")
parser.add_argument("--hsr-parsimony", type=float, default=1.5, help="Peso de parcimonia (BIC) do HPSR")
parser.add_argument(
    "--hsr-modes",
    default="avx2,mixed",
    help="Lista separada por virgula: sse2,avx2-nofma,avx2,avx512,auto,mixed",
)
parser.add_argument(
    "--ops",
    default=",".join(ALL_17_OPS),
    help="Lista separada por virgula de operadores (padrao: 17 operadores)",
)
parser.add_argument("--cmd-timeout", type=float, default=240.0, help="Timeout (s) por execucao HPSR")
parser.add_argument("--pysr-iters", type=int, default=200, help="niterations do PySR sem --fair-budget")
parser.add_argument("--pysr-timeout", type=float, default=0.0, help="Se >0, fixa timeout do PySR")
parser.add_argument(
    "--fair-budget",
    action="store_true",
    help="Usa o tempo do primeiro modo JIT do HPSR como orcamento de tempo do PySR",
)
parser.add_argument("--turbo", action="store_true", help="Ativa LoopVectorization (turbo=True) no PySR")
parser.add_argument("--no-bumper", action="store_true", help="Desativa bumper=True no PySR")
parser.add_argument(
    "--pysr-select",
    choices=["bic", "best", "accuracy"],
    default="bic",
    help="Criterio de escolha final da formula no PySR (bic=mesmo criterio do HPSR)",
)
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
    try:
        import sympy as sp
    except ImportError:
        sp = None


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


def generate_split(
    rng: np.random.Generator,
    ranges: List[Tuple[float, float]],
    n_samples: int,
    fn: Callable[[np.ndarray], np.ndarray],
    noise_level: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    cols = [rng.uniform(lo, hi, size=n_samples) for (lo, hi) in ranges]
    X = np.column_stack(cols)
    y_clean = np.asarray(fn(X), dtype=np.float64)

    finite_mask = np.isfinite(y_clean)
    if not np.all(finite_mask):
        y_clean = np.where(finite_mask, y_clean, 0.0)

    if noise_level > 0.0:
        std_y = float(np.std(y_clean))
        sigma = noise_level * (std_y if std_y > 0.0 else 1.0)
        noise = rng.normal(0.0, sigma, size=n_samples)
        y_noisy = y_clean + noise
        noise_var = float(np.mean(noise ** 2))
    else:
        y_noisy = y_clean.copy()
        noise_var = 0.0
    return X, y_clean, y_noisy, noise_var


def save_csv(path: Path, var_names: List[str], X: np.ndarray, y: np.ndarray) -> None:
    header = ",".join(var_names + ["y"])
    data = np.column_stack([X, y])
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.15g")


def eval_predictions(y_pred: np.ndarray, y_true: np.ndarray) -> Tuple[float, float]:
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if not np.all(np.isfinite(y_pred)):
        return float("inf"), float("-inf")
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum(err ** 2))
    r2 = 1.0 - sse / sst if sst > 1e-15 else 1.0
    return mse, r2


def mode_to_jit_args(mode_key: str) -> Tuple[str, List[str]]:
    k = mode_key.strip().lower()
    if k in ("jit", "auto", "jit-fused"):
        return "HPSR JIT Auto+FMA", ["--jit", "--simd", "auto"]
    if k == "sse2":
        return "HPSR JIT SSE2", ["--jit", "--simd", "sse2", "--no-fma"]
    if k in ("avx2-nofma", "avx2_nofma"):
        return "HPSR JIT AVX2 noFMA", ["--jit", "--simd", "avx2", "--no-fma"]
    if k in ("avx2", "avx2-fma", "avx2_fma"):
        return "HPSR JIT AVX2+FMA", ["--jit", "--simd", "avx2"]
    if k in ("avx512", "avx512-fma", "avx512_fma"):
        return "HPSR JIT AVX512+FMA", ["--jit", "--simd", "avx512"]
    if k in ("mixed", "jit-mixed", "f32-f64"):
        return "HPSR JIT Mixed", ["--jit", "--simd", "auto", "--mixed-precision"]
    raise ValueError(f"Modo JIT desconhecido: '{mode_key}'")


def _relu_sympy(x):
    if sp is not None:
        return sp.Max(x, 0)
    return max(x, 0.0)

def split_ops_for_backends(ops: List[str]) -> Tuple[List[str], List[str], Dict[str, Callable]]:
    """Separa binarios e unarios para o PySR e registra extra_sympy_mappings."""
    binary_ops: List[str] = []
    unary_ops: List[str] = []
    extra_sympy_mappings: Dict[str, Callable] = {}

    known_binary = {"+", "-", "*", "/", "^"}
    known_native_unary = {"abs", "sqrt", "exp", "log", "sin", "cos", "tanh"}

    for op in ops:
        if op in known_binary:
            binary_ops.append(op)
        elif op == "neg":
            unary_ops.append("neg_op(x) = -x")
            extra_sympy_mappings["neg_op"] = lambda x: -x
        elif op == "square":
            unary_ops.append("square(x) = x * x")
            extra_sympy_mappings["square"] = lambda x: x * x
        elif op == "cube":
            unary_ops.append("cube(x) = x * x * x")
            extra_sympy_mappings["cube"] = lambda x: x * x * x
        elif op == "inv":
            unary_ops.append("inv_op(x) = one(x) / x")
            extra_sympy_mappings["inv_op"] = lambda x: 1.0 / x
        elif op == "relu":
            unary_ops.append("relu_op(x) = max(x, zero(x))")
            extra_sympy_mappings["relu_op"] = _relu_sympy
        elif op in known_native_unary:
            unary_ops.append(op)
        else:
            unary_ops.append(op)

    return binary_ops, unary_ops, extra_sympy_mappings
def run_hsr_jit(
    binary: str,
    train_csv: Path,
    interp_csv: Path,
    extrap_csv: Path,
    ops: List[str],
    mode_key: str,
    seed: int,
) -> Optional[RunResult]:
    label, extra_flags = mode_to_jit_args(mode_key)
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
        "--seed", str(seed),
        "--machine",
    ]
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)

    timeout = args.cmd_timeout if args.cmd_timeout > 0 else None
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        print(f"  [AVISO] {label} excedeu {args.cmd_timeout:.1f}s.", flush=True)
        return RunResult(
            engine=label,
            time_s=elapsed,
            complexity=-1,
            train_mse=float("nan"),
            interp_mse=float("nan"),
            interp_r2=float("nan"),
            extrap_mse=float("nan"),
            extrap_r2=float("nan"),
            formula="<TIMEOUT>",
            timed_out=True,
        )

    if proc.returncode != 0:
        combined = f"{proc.stderr}\n{proc.stdout}"
        if "nao suporta" in combined.lower() or "not supported" in combined.lower():
            print(f"  [INFO] {label} nao suportado nesta CPU (pulado).", flush=True)
            return None
        raise RuntimeError(f"HSR falhou ({proc.returncode}) para {label}:\n{combined}")

    line = next((l for l in proc.stdout.splitlines() if l.startswith("MACHINE|")), None)
    if line is None:
        raise RuntimeError(f"Saida MACHINE nao encontrada para {label}:\n{proc.stdout}")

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


def build_pysr_model(
    ops: List[str],
    niterations: int,
    n_samples: int,
    populations: int = 15,
    population_size: int = 33,
    maxsize: int = 20,
    timeout_s: Optional[float] = None,
):
    binary_ops, unary_ops, extra_sympy_mappings = split_ops_for_backends(ops)
    sig = inspect.signature(PySRRegressor.__init__).parameters
    use_batching = n_samples > 512

    kwargs = dict(
        niterations=niterations,
        binary_operators=binary_ops,
        unary_operators=unary_ops,
        maxsize=maxsize,
        populations=populations,
        population_size=population_size,
        model_selection="best" if args.pysr_select == "bic" else args.pysr_select,
        batching=use_batching,
        batch_size=min(n_samples, 256) if use_batching else n_samples,
        verbosity=0,
        progress=False,
    )
    if extra_sympy_mappings and "extra_sympy_mappings" in sig:
        kwargs["extra_sympy_mappings"] = extra_sympy_mappings
    if "tournament_selection_n" in sig:
        kwargs["tournament_selection_n"] = min(10, max(2, population_size - 1))
    if "parallelism" in sig:
        kwargs["parallelism"] = "multithreading"
    elif "multithreading" in sig:
        kwargs["multithreading"] = True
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


def warmup_pysr(ops: List[str]) -> None:
    print("Aquecendo Julia/PySR (fora do cronometro)...", flush=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    X_w = rng.uniform(0.2, 2.0, size=(32, 2))
    y_w = 2.0 * X_w[:, 0] + 0.5 * X_w[:, 1]
    model = build_pysr_model(
        ops,
        niterations=1,
        n_samples=32,
        populations=2,
        population_size=33,
        timeout_s=None,
    )
    model.fit(X_w, y_w, variable_names=["x0", "x1"])
    print(f"Warmup concluido em {time.perf_counter() - t0:.2f}s.\n", flush=True)


def run_pysr(
    bc: BenchmarkCase,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_in: np.ndarray,
    y_in: np.ndarray,
    X_ex: np.ndarray,
    y_ex: np.ndarray,
    budget_s: Optional[float],
) -> RunResult:
    effective_timeout = budget_s if budget_s is not None else (
        args.pysr_timeout if args.pysr_timeout > 0 else None
    )
    iters = 100000 if (effective_timeout is not None and effective_timeout > 0) else args.pysr_iters

    model = build_pysr_model(
        bc.ops,
        niterations=iters,
        n_samples=len(y_tr),
        timeout_s=effective_timeout,
    )

    t0 = time.perf_counter()
    model.fit(X_tr, y_tr, variable_names=bc.var_names)
    elapsed = time.perf_counter() - t0

    chosen_idx: Optional[int] = None
    eqs = getattr(model, "equations_", None)
    if args.pysr_select == "bic" and eqs is not None and len(eqs) > 0:
        n = float(max(len(y_tr), 2))
        log_n = math.log(n)
        best_bic = float("inf")
        for idx, row in eqs.iterrows():
            loss = float(row["loss"])
            comp = float(row["complexity"])
            if not math.isfinite(loss) or loss <= 0.0:
                continue
            bic = n * math.log(max(loss, 1e-16)) + args.hsr_parsimony * comp * log_n
            if bic < best_bic:
                best_bic = bic
                chosen_idx = idx

    if chosen_idx is not None:
        row = eqs.loc[chosen_idx]
        complexity = int(row["complexity"])
        try:
            formula = str(model.sympy(chosen_idx))
        except Exception:
            formula = str(row["equation"])
        pred_tr = model.predict(X_tr, index=chosen_idx)
        pred_in = model.predict(X_in, index=chosen_idx)
        pred_ex = model.predict(X_ex, index=chosen_idx)
    else:
        row = model.get_best()
        complexity = int(row["complexity"])
        try:
            formula = str(model.sympy())
        except Exception:
            formula = str(row["equation"])
        pred_tr = model.predict(X_tr)
        pred_in = model.predict(X_in)
        pred_ex = model.predict(X_ex)

    train_mse, _ = eval_predictions(pred_tr, y_tr)
    interp_mse, interp_r2 = eval_predictions(pred_in, y_in)
    extrap_mse, extrap_r2 = eval_predictions(pred_ex, y_ex)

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


def print_table(results: List[RunResult]) -> None:
    header = (
        f"{'Motor':<20} | {'Tempo(s)':>8} | {'Nos':>4} | "
        f"{'MSE Treino':>11} | {'MSE Interp':>11} | {'R2 Interp':>9} | {'R2 Extrap':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r.engine:<20} | {r.time_s:>8.3f} | {r.complexity:>4d} | "
            f"{r.train_mse:>11.3e} | {r.interp_mse:>11.3e} | "
            f"{r.interp_r2:>9.5f} | {r.extrap_r2:>9.5f}"
        )
    print("\nFormulas descobertas:")
    for r in results:
        print(f"  - {r.engine:<19}: {r.formula}")
    print()


def build_suite(ops: List[str]) -> List[BenchmarkCase]:
    return [
        BenchmarkCase(
            name="1 - Polinomio + unarios HW + distrator (x2)",
            true_formula="2.5*square(x0) - 1.4*x0*x1 + 0.75*abs(x1) + 3.2   (x2 irrelevante)",
            var_names=["x0", "x1", "x2"],
            ops=ops,
            train_ranges=[(-2.5, 2.5), (-2.5, 2.5), (-2.5, 2.5)],
            extrap_ranges=[(2.5, 4.0), (2.5, 4.0), (-4.0, 4.0)],
            noise_level=0.01,
            fn=lambda X: 2.5 * (X[:, 0] ** 2) - 1.4 * X[:, 0] * X[:, 1] + 0.75 * np.abs(X[:, 1]) + 3.2,
        ),
        BenchmarkCase(
            name="2 - Lei Inversa Quadratica + sqrt + inv",
            true_formula="1.85 * x0 * sqrt(x1) / square(x2)",
            var_names=["x0", "x1", "x2"],
            ops=ops,
            train_ranges=[(0.5, 4.0), (0.5, 4.0), (1.0, 4.0)],
            extrap_ranges=[(4.0, 6.0), (4.0, 6.0), (0.8, 2.0)],
            noise_level=0.005,
            fn=lambda X: 1.85 * X[:, 0] * np.sqrt(X[:, 1]) / (X[:, 2] ** 2),
        ),
        BenchmarkCase(
            name="3 - Oscilador Amortecido Transcendental (exp, cos, cube)",
            true_formula="2.4 * exp(-0.35 * x0) * cos(1.8 * x0 + 0.4) + 0.15 * cube(x1)",
            var_names=["x0", "x1"],
            ops=ops,
            train_ranges=[(0.0, 5.0), (-1.5, 1.5)],
            extrap_ranges=[(5.0, 7.0), (-2.5, 2.5)],
            noise_level=0.005,
            fn=lambda X: 2.4 * np.exp(-0.35 * X[:, 0]) * np.cos(1.8 * X[:, 0] + 0.4) + 0.15 * (X[:, 1] ** 3),
        ),
        BenchmarkCase(
            name="4 - Potencia, Logaritmo e Saturacao (pow, log, tanh, sin)",
            true_formula="1.2 * (x0 ^ 0.75) * log(x1 + 1.0) + 0.8 * tanh(1.4 * x2) + 0.2 * sin(x0)",
            var_names=["x0", "x1", "x2"],
            ops=ops,
            train_ranges=[(0.2, 4.0), (0.1, 4.0), (-2.0, 2.0)],
            extrap_ranges=[(4.0, 6.0), (4.0, 6.0), (-3.0, 3.0)],
            noise_level=0.005,
            fn=lambda X: (
                1.2 * (X[:, 0] ** 0.75) * np.log(X[:, 1] + 1.0)
                + 0.8 * np.tanh(1.4 * X[:, 2])
                + 0.2 * np.sin(X[:, 0])
            ),
        ),
    ]


def main() -> None:
    ops = [op.strip() for op in args.ops.split(",") if op.strip()]
    if not ops:
        print("Nenhum operador especificado em --ops.", file=sys.stderr)
        sys.exit(1)

    requested_modes = [m.strip() for m in args.hsr_modes.split(",") if m.strip()]
    for m in requested_modes:
        mode_to_jit_args(m)

    bin_path = Path(args.hsr_bin)
    if requested_modes and not bin_path.is_file():
        print(
            f"Binario '{args.hsr_bin}' nao encontrado. Compile antes, ex.:\n"
            f"  cmake -B build && cmake --build build -j",
            file=sys.stderr,
        )
        sys.exit(1)

    suite = build_suite(ops)
    if args.case < 0 or args.case > len(suite):
        print(f"--case deve estar entre 0 e {len(suite)}.", file=sys.stderr)
        sys.exit(1)

    selected = suite if args.case == 0 else [suite[args.case - 1]]

    print(
        f"Comparativo Justo: HPSR (JIT, {len(ops)} ops) vs PySR | threads={args.threads} | "
        f"train={args.samples} | test={args.test_samples} | fair_budget={args.fair_budget}\n"
        f"HSR(modes={','.join(requested_modes)}, pop={args.hsr_pop}, gens={args.hsr_gens}, "
        f"pat={args.hsr_patience}, lbfgs={args.hsr_lbfgs_iter}, parsimony={args.hsr_parsimony}) | "
        f"PySR(skip={args.skip_pysr}, iters={args.pysr_iters}, turbo={args.turbo}, "
        f"bumper={not args.no_bumper}, sel={args.pysr_select})\n",
        flush=True,
    )

    if not args.skip_pysr:
        warmup_pysr(ops)

    with tempfile.TemporaryDirectory(prefix="hpsr_vs_pysr_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, bc in enumerate(selected, start=1):
            data_rng = np.random.default_rng(args.seed + idx * 1000)
            X_tr, _, y_tr, noise_var = generate_split(
                data_rng, bc.train_ranges, args.samples, bc.fn, bc.noise_level
            )
            X_in, y_in, _, _ = generate_split(
                data_rng, bc.train_ranges, args.test_samples, bc.fn, 0.0
            )
            X_ex, y_ex, _, _ = generate_split(
                data_rng, bc.extrap_ranges, args.test_samples, bc.fn, 0.0
            )

            train_csv = tmp / f"case{idx}_train.csv"
            interp_csv = tmp / f"case{idx}_interp.csv"
            extrap_csv = tmp / f"case{idx}_extrap.csv"
            save_csv(train_csv, bc.var_names, X_tr, y_tr)
            save_csv(interp_csv, bc.var_names, X_in, y_in)
            save_csv(extrap_csv, bc.var_names, X_ex, y_ex)

            print("=" * 94, flush=True)
            print(f"Benchmark    : {bc.name}", flush=True)
            print(f"Formula real : {bc.true_formula}", flush=True)
            print(
                f"Operadores   : {','.join(bc.ops)} | "
                f"Piso MSE ruido: ~{noise_var:.3e} ({bc.noise_level*100:.1f}%)\n",
                flush=True,
            )

            results: List[RunResult] = []
            hsr_budget: Optional[float] = None

            for m in requested_modes:
                res = run_hsr_jit(
                    str(bin_path), train_csv, interp_csv, extrap_csv, bc.ops, m, args.seed
                )
                if res is not None:
                    results.append(res)
                    if hsr_budget is None and not res.timed_out:
                        hsr_budget = res.time_s

            if not args.skip_pysr:
                budget_arg = hsr_budget if args.fair_budget else None
                results.append(
                    run_pysr(bc, X_tr, y_tr, X_in, y_in, X_ex, y_ex, budget_arg)
                )

            print_table(results)


if __name__ == "__main__":
    main()