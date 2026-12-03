from contextlib import closing
from pathlib import Path

from loopqwen.exhibit_retrieval import ask, open_index, route_report
from loopqwen.io import read


def test_published_index_rebinds_to_public_values_and_preserves_the_lookup():
    case = read("examples/procedure/exhibit-demonstrations.json")[0]
    initial = case["original"]
    amended = initial.replace(*case["edit"])
    with closing(
        open_index(Path("research/data/generalist-exhibit-examples.sqlite"))
    ) as db:
        for doc, expected in ((initial, "24"), (amended, "30")):
            calculation = ask(db, doc + "\n\n" + case["questions"][0])
            assert calculation["method"] == "executed"
            assert calculation["answer"] == expected
            lookup = ask(db, doc + "\n\n" + case["questions"][1])
            assert lookup["answer"] == "$300"
        # The same compiled demonstration must bind an amount absent from either edition.
        changed = initial.replace("$144", "$198")
        interleaved = (
            "This is an additional report note.\n"
            + changed
            + "\nSee note 2.\n\n"
            + case["questions"][0]
        )
        assert route_report(db, interleaved)["answer"] == "33"
        assert route_report(db, initial + "\n\n" + interleaved) is None
        assert route_report(db, "Which person arrived first?") is None
