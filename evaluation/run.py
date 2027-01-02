"""Run on synthetic public fixtures by default. Reports contain per-case metrics and timings."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from app.config import Settings
from app.embeddings import Embeddings
from app.generation import LocalGenerator
from app.indexing import prepare_index
from app.pipeline import Pipeline
from app.retrieval import Retriever
from .answers import answer_metrics
from .case_validation import validate_disjoint_questions
from .metrics import macro, retrieval_metrics

HERE = Path(__file__).parent


def read_cases(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) and
            isinstance(row.get("question"), str) for row in rows):
        raise ValueError("Expected a nonempty JSON array of annotated questions")
    return rows


class Timed:
    def __init__(self, component):
        self.component = component
        self.elapsed = 0.0

    def __getattr__(self, name):
        return getattr(self.component, name)

    def _call(self, fn, *args):
        start = perf_counter()
        try:
            return fn(*args)
        finally:
            self.elapsed = perf_counter() - start

    def search(self, question):
        return self._call(self.component.search, question)

    def generate(self, prompt):
        return self._call(self.component.generate, prompt)


def calibrate(store, encoder, settings, cases):
    search = Retriever(store, encoder, settings.model_copy(update={"threshold": -1, "top_k": 100}))
    observations = [(h.score, h.chunk.source in row["relevant"])
                    for row in cases for h in search.search(row["question"])]
    curve = []
    for threshold in (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
        tp = sum(score >= threshold and good for score, good in observations)
        positives = sum(good for _, good in observations)
        selected = sum(score >= threshold for score, _ in observations)
        curve.append({"threshold": threshold, "f1": 2 * tp / max(1, positives + selected)})
    return max(curve, key=lambda item: item["f1"])["threshold"], curve


def run(args):
    cases = read_cases(args.cases)
    calibration_cases = read_cases(args.calibration) if args.calibration else None
    if calibration_cases is not None:
        validate_disjoint_questions(cases, calibration_cases)
    base = Settings.from_env().model_copy(update={"documents": args.documents})
    with TemporaryDirectory() as directory:
        settings = base.model_copy(update={"storage": Path(directory)})
        encoder = Embeddings(settings)
        start = perf_counter()
        store, issues = prepare_index(settings, encoder)
        indexing = perf_counter() - start
        if issues:
            raise ValueError("Resolve ingestion warnings before evaluation")
        chunks = {c.chunk_id: c for c in store.chunks}
        for row in cases:
            relevant = [c.text for c in chunks.values() if c.source in row.get("relevant", [])]
            if any(not any(term in text for text in relevant)
                   for term in row.get("required", []) + row.get("exceptions", [])):
                raise ValueError("Reference annotation absent from its source")
        threshold, curve = base.threshold, []
        if calibration_cases is not None:
            threshold, curve = calibrate(store, encoder, settings, calibration_cases)
        settings = settings.model_copy(update={"threshold": threshold})
        retriever = Timed(Retriever(store, encoder, settings))
        generator = Timed(LocalGenerator(settings))
        pipeline = Pipeline(retriever, generator)
        records = []
        for row in cases:
            generator.elapsed = 0.0
            start = perf_counter()
            response = pipeline.ask(row["question"])
            elapsed = perf_counter() - start
            scores = retrieval_metrics([h.source for h in response.retrieval], row.get("relevant"),
                                       settings.top_k)
            scores.update(answer_metrics(response, row, chunks))
            records.append({"question": row["question"], "expected": row.get("status"),
                            "response": response.model_dump(), "metrics": scores,
                            "retrieval_s": retriever.elapsed, "generation_s": generator.elapsed,
                            "total_s": elapsed})
        report = {"encoder": encoder.name, "generator": settings.generator_model,
                  "k": settings.top_k, "threshold": threshold, "hybrid": settings.hybrid,
                  "indexing_s": indexing, "calibration": curve, "cases": records,
                  "metrics": macro([r["metrics"] for r in records]),
                  "latency_s": macro([{k: r[k] for k in ("retrieval_s", "generation_s", "total_s")}
                                      for r in records])}
        if args.baseline_model:
            baseline = settings.model_copy(update={"embedding_model": args.baseline_model,
                                                   "threshold": -1.0, "hybrid": False,
                                                   "neighbors": False})
            original = Embeddings(baseline)
            index, _ = prepare_index(baseline, original)
            search = Retriever(index, original, baseline)
            report["baseline_retrieval"] = macro([retrieval_metrics(
                [h.chunk.source for h in search.search(row["question"])], row.get("relevant"),
                baseline.top_k) for row in cases])
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=HERE / "cases.json")
    parser.add_argument("--documents", type=Path, default=HERE / "policies")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--baseline-model")
    parser.add_argument("--out", type=Path, default=Path("evaluation/runs/report.json"))
    args = parser.parse_args()
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
