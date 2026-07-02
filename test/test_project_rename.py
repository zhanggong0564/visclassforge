def test_visclassforge_package_and_scope_are_importable():
    import visclassforge
    from visclassforge.registry import MODELS

    assert visclassforge.__name__ == 'visclassforge'
    assert MODELS.scope == 'visclassforge'
