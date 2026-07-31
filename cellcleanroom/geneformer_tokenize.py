"""Tokenize a Geneformer-ready H5AD with the official Geneformer tokenizer."""

from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path


def _load_transcriptome_tokenizer():
    """Load the official tokenizer without importing optional Geneformer stacks."""

    try:
        from geneformer import TranscriptomeTokenizer

        return TranscriptomeTokenizer
    except (ImportError, ModuleNotFoundError):
        spec = importlib.util.find_spec("geneformer")
        if spec is None or not spec.submodule_search_locations:
            raise
        package_dir = Path(next(iter(spec.submodule_search_locations)))
        package_name = "_cellcleanroom_geneformer_minimal"
        package = types.ModuleType(package_name)
        package.__path__ = [str(package_dir)]
        package.GENE_MEDIAN_FILE = package_dir / "gene_median_dictionary_gc104M.pkl"
        package.TOKEN_DICTIONARY_FILE = package_dir / "token_dictionary_gc104M.pkl"
        package.ENSEMBL_MAPPING_FILE = package_dir / "ensembl_mapping_dict_gc104M.pkl"
        package.GENE_MEDIAN_FILE_30M = package_dir / "gene_dictionaries_30m/gene_median_dictionary_gc30M.pkl"
        package.TOKEN_DICTIONARY_FILE_30M = package_dir / "gene_dictionaries_30m/token_dictionary_gc30M.pkl"
        package.ENSEMBL_MAPPING_FILE_30M = package_dir / "gene_dictionaries_30m/ensembl_mapping_dict_gc30M.pkl"
        sys.modules[package_name] = package

        tokenizer_spec = importlib.util.spec_from_file_location(
            f"{package_name}.tokenizer",
            package_dir / "tokenizer.py",
        )
        if tokenizer_spec is None or tokenizer_spec.loader is None:
            raise ImportError(f"Could not load Geneformer tokenizer from {package_dir}")
        module = importlib.util.module_from_spec(tokenizer_spec)
        sys.modules[tokenizer_spec.name] = module
        tokenizer_spec.loader.exec_module(module)
        return module.TranscriptomeTokenizer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--input-identifier", default="")
    parser.add_argument("--model-version", default="V1", choices=["V1", "V2"])
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--attrs",
        default="cellcleanroom_cell_id,donor_id,tissue,Manually_curated_celltype,cell_type",
        help="Comma-separated obs fields to carry into the tokenized dataset.",
    )
    args = parser.parse_args(argv)

    TranscriptomeTokenizer = _load_transcriptome_tokenizer()

    attrs = [item.strip() for item in args.attrs.split(",") if item.strip()]
    attr_dict = {attr: attr for attr in attrs}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = TranscriptomeTokenizer(
        attr_dict,
        nproc=args.nproc,
        chunk_size=args.chunk_size,
        model_version=args.model_version,
    )
    tokenizer.tokenize_data(
        args.input_dir,
        args.output_dir,
        args.output_prefix,
        file_format="h5ad",
        input_identifier=args.input_identifier,
    )
    print(f"Wrote tokenized Geneformer dataset to {out_dir / (args.output_prefix + '.dataset')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
