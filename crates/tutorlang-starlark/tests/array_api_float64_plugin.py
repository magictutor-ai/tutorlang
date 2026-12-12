"""Pytest plugin restricting official array-api-tests Hypothesis strategies to real float64."""


def pytest_configure(config):
    from array_api_tests import dtype_helpers as dh
    from array_api_tests import _array_module as xp

    dh.complex_dtypes = ()
    dh.all_float_dtypes = dh.real_float_dtypes
    dh.numeric_dtypes = dh.real_float_dtypes
    dh.real_dtypes = dh.real_float_dtypes
    dh.all_dtypes = (xp.bool,) + dh.real_float_dtypes
    dh.kind_to_dtypes["complex floating"] = ()
    dh.kind_to_dtypes["numeric"] = dh.real_float_dtypes
    dh.promotion_table = dh.EqualityMapping(
        [
            ((d1, d2), out)
            for (d1, d2), out in dh.promotion_table.items()
            if d1 in dh.real_float_dtypes and d2 in dh.real_float_dtypes
        ]
    )
