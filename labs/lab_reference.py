"""Выбор точного решения в редакторах задач лабораторных 6 и 7."""

import ast

import numpy as np


def load_problem_functions(code, parameters, template, variant_formula, variant_parameters, names,
                           builtin_exact=None):
    # В старых версиях редактора формула варианта находилась прямо в def exact.
    # Распознаём её и в ранее сохранённом тексте задачи.
    tree = ast.parse(code)
    legacy = ast.dump(ast.parse(variant_formula).body[0])
    for i, node in enumerate(tree.body):
        if ast.dump(node) == legacy:
            tree.body[i] = ast.copy_location(ast.parse("exact = variant_exact").body[0], node)
        elif (isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
              and node.value.id == "auto_exact"):
            node.value.id = "variant_exact"

    namespace = {"np": np, **parameters}
    exec(variant_formula, namespace)
    variant = namespace.pop("exact")
    if builtin_exact is not None:
        variant = builtin_exact
    namespace.update(variant_exact=variant, auto_exact=variant)
    exec(compile(tree, "<functions>", "exec"), namespace)
    for name in names:
        if not callable(namespace.get(name)):
            raise ValueError(f"Определите функцию {name} в редакторе.")

    exact = namespace.get("exact")
    if exact is variant:
        if not variant_parameters or ast.dump(tree) != ast.dump(ast.parse(template)):
            exact = None
    elif exact is not None and not callable(exact):
        raise ValueError("Задайте функцию exact или укажите exact = None.")
    return {**{name: namespace[name] for name in names}, "exact": exact}
