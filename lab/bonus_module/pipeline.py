"""Bônus — ETL de vinhos com validação e exportação dos resultados.

Uso (na raiz do repositório):
    python -m lab.bonus_module.pipeline
    python -m lab.bonus_module.pipeline --input lab/outputs/bonus/invalid_input.csv

As saídas só são geradas após todas as validações passarem:
    lab/outputs/bonus/summary.csv
    lab/outputs/bonus/summary.md
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = LAB_DIR.parent
# Permite executar também com `python lab/bonus_module/pipeline.py`.
sys.path.insert(0, str(REPO_ROOT))

from lab.eda_module.analysis import (  # noqa: E402
    missing_values_report,
    rating_stats_by_variety,
)
from lab.pandas_module.transformations import clean_ratings, load_wines  # noqa: E402

DEFAULT_INPUT = LAB_DIR / "data" / "train_sample.csv"
OUTPUT_DIR = LAB_DIR / "outputs" / "bonus"
CSV_PATH = OUTPUT_DIR / "summary.csv"
MD_PATH = OUTPUT_DIR / "summary.md"
EXPECTED_COLUMNS = ["name", "region", "variety", "rating", "notes"]
UNKNOWN_VARIETY = "Unknown"

logger = logging.getLogger("bonus_etl")


class PipelineError(Exception):
    """Falha de validação do ETL; a mensagem explica a causa."""


@dataclass
class CleaningReport:
    rows_read: int
    ratings_removed: int
    unknown_variety_rows: int
    rows_output: int


def extract(path: Path) -> pd.DataFrame:
    """Lê o CSV de ``path`` e valida arquivo, colunas e conteúdo."""
    if not path.is_file():
        raise PipelineError(f"arquivo de entrada não encontrado: {path}")
    try:
        df = load_wines(str(path))
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"arquivo de entrada sem conteúdo: {path}") from exc

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise PipelineError(f"colunas ausentes na entrada: {', '.join(missing_cols)}")
    if df.empty:
        raise PipelineError("a entrada não contém registros.")
    return df


def label_unknown_variety(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove espaços de ``variety`` e rotula nulos ou vazios como ``Unknown``."""
    result = df.copy()
    variety = result["variety"].astype("string").str.strip()
    blank = (variety == "").fillna(False).astype(bool)
    missing = variety.isna() | blank
    result["variety"] = variety.mask(missing, UNKNOWN_VARIETY).astype(object)
    return result, int(missing.sum())


def validate_transformed(df: pd.DataFrame) -> None:
    """Garante que os dados limpos estão prontos para a agregação."""
    if df.empty:
        raise PipelineError("nenhum registro válido restou após a limpeza de ratings.")
    if not pd.api.types.is_numeric_dtype(df["rating"]):
        raise PipelineError("a coluna rating não é numérica após a limpeza.")
    if df["rating"].isna().any():
        raise PipelineError("há ratings nulos após a limpeza.")
    non_finite = int((~np.isfinite(df["rating"])).sum())
    if non_finite:
        raise PipelineError(f"{non_finite} rating(s) infinito(s) após a limpeza.")
    if df["variety"].isna().any() or (df["variety"].astype(str).str.strip() == "").any():
        raise PipelineError("há variedades nulas ou em branco após a transformação.")


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega por variedade no contrato: variety, wine_count, avg_rating."""
    stats = rating_stats_by_variety(df).reset_index()
    summary = stats.rename(columns={"count": "wine_count", "mean": "avg_rating"})
    summary = summary[["variety", "wine_count", "avg_rating"]]
    return summary.sort_values(
        ["wine_count", "variety"], ascending=[False, True]
    ).reset_index(drop=True)


def validate_summary(summary: pd.DataFrame, expected_rows: int) -> None:
    """Confere conservação de linhas, unicidade das variedades e médias finitas."""
    total = int(summary["wine_count"].sum())
    if total != expected_rows:
        raise PipelineError(
            f"soma de wine_count ({total}) difere das linhas limpas ({expected_rows})."
        )
    if not summary["variety"].is_unique:
        raise PipelineError("há variedades repetidas no resumo.")
    if not np.isfinite(summary["avg_rating"]).all():
        raise PipelineError("há médias de rating não finitas no resumo.")


def _escape_markdown(text: str) -> str:
    """Escapa caracteres que quebrariam uma célula de tabela Markdown."""
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def build_markdown(summary: pd.DataFrame, report: CleaningReport) -> str:
    """Monta o relatório Markdown com contagens e a tabela por variedade."""
    lines = [
        "# Bônus — Resumo do ETL de vinhos",
        "",
        f"- Linhas lidas: {report.rows_read}",
        f"- Ratings removidos: {report.ratings_removed}",
        f"- Linhas na saída: {report.rows_output}",
        f"- Variedades preenchidas com {UNKNOWN_VARIETY}: {report.unknown_variety_rows}",
        "",
        "| variety | wine_count | avg_rating |",
        "| --- | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {_escape_markdown(row.variety)} | {row.wine_count} | {row.avg_rating:.2f} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(summary: pd.DataFrame, report: CleaningReport) -> None:
    """Grava CSV e Markdown; chamada somente após as validações."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(CSV_PATH, index=False, encoding="utf-8")
    MD_PATH.write_text(build_markdown(summary, report), encoding="utf-8")


def _remove_previous_outputs() -> None:
    """Remove saídas de execuções anteriores para não reaproveitá-las em falhas."""
    for path in (CSV_PATH, MD_PATH):
        path.unlink(missing_ok=True)


def run(input_path: Path) -> None:
    """Executa o ETL completo: extração, transformação, validação e exportação."""
    _remove_previous_outputs()

    raw = extract(input_path)
    logger.info("Linhas lidas: %d", len(raw))
    logger.info("Nulos antes da limpeza:\n%s", missing_values_report(raw).to_string())

    cleaned = clean_ratings(raw)
    ratings_removed = len(raw) - len(cleaned)
    logger.info("Ratings removidos: %d", ratings_removed)

    labeled, unknown_rows = label_unknown_variety(cleaned)
    logger.info("Variedades preenchidas com %s: %d", UNKNOWN_VARIETY, unknown_rows)

    validate_transformed(labeled)
    logger.info("Nulos após a transformação:\n%s", missing_values_report(labeled).to_string())

    summary = build_summary(labeled)
    validate_summary(summary, len(labeled))

    report = CleaningReport(
        rows_read=len(raw),
        ratings_removed=ratings_removed,
        unknown_variety_rows=unknown_rows,
        rows_output=len(labeled),
    )
    write_outputs(summary, report)
    logger.info("Resultado gravado em %s e %s", CSV_PATH, MD_PATH)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ETL do bônus sobre a base de vinhos.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="CSV de entrada (padrão: lab/data/train_sample.csv).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        run(args.input)
    except PipelineError as exc:
        logger.error("Falha no ETL: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
