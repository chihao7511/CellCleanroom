from types import SimpleNamespace

from cellcleanroom.uce_compat import configure_anndata_write_compat


def test_configure_anndata_write_compat_disables_nullable_string_output():
    fake_anndata = SimpleNamespace(
        settings=SimpleNamespace(allow_write_nullable_strings=None)
    )

    configure_anndata_write_compat(fake_anndata)

    assert fake_anndata.settings.allow_write_nullable_strings is False

