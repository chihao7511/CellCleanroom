from types import SimpleNamespace

from cellcleanroom.scgpt_embed import _embed_with_compatible_return


def test_embed_with_compatible_return_avoids_legacy_anndata_constructor():
    calls = []
    returned = SimpleNamespace(obsm={"X_scGPT": [[1.0, 2.0]]})

    def fake_embed_data(*args, **kwargs):
        calls.append((args, kwargs))
        return returned

    result = _embed_with_compatible_return(
        fake_embed_data,
        "input.h5ad",
        "model_dir",
        gene_col="feature_name",
        max_length=512,
        batch_size=32,
        device="cpu",
    )

    assert result is returned
    assert calls[0][1]["return_new_adata"] is False

