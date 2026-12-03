"""Execute real Git parent queries and SQLite amendments against independent references."""

import itertools
import os
import random
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from loopqwen.io import save
from scripts.procedure_routing import OUT


def git_world(root, seed):
    rng = random.Random("procedure-git-" + str(seed))
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
        "GIT_AUTHOR_DATE": "2020-01-01T00:00:00+00:00",
        "GIT_COMMITTER_DATE": "2020-01-01T00:00:00+00:00",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }

    def git(*args, data=None):
        return subprocess.run(
            ["git", "-C", root, *args],
            input=data,
            text=True,
            capture_output=True,
            check=True,
            env=env,
        ).stdout.strip()

    git("init", "-q")
    names = rng.sample(
        ("shipping", "crane", "press", "oven", "loading", "crates", "paint"), 3
    )
    files = [n + ".txt" for n in names]
    vals = rng.sample("ABCDEFGH", 4)

    def tree(values):
        entries = []
        for n, v in zip(files, values):
            oid = git("hash-object", "-w", "--stdin", data=v + "\n")
            entries.append("100644 blob " + oid + "\t" + n)
        return git("mktree", data="\n".join(entries) + "\n")

    original = tree([vals[0], vals[1], vals[2]])
    base = git("commit-tree", original, "-m", "base")
    branch = [tree([vals[0], vals[1], vals[2]]), tree([vals[3], vals[1], vals[2]])]
    left, right = [
        git("commit-tree", t, "-p", base, "-m", names[i]) for i, t in enumerate(branch)
    ]
    results = []
    for edition, parents in enumerate(((left, right), (right, left))):
        tip = git(
            "commit-tree", original, "-p", parents[0], "-p", parents[1], "-m", "merge"
        )
        # Parsing the commit checks that both edges really exist in the enrolled order.
        assert git("cat-file", "-p", tip).splitlines()[1:3] == [
            "parent " + p for p in parents
        ]
        for rank, i in itertools.product((1, 2), range(2)):
            query = tip + f"^{rank}:" + files[i]
            start = time.perf_counter()
            actual = git("show", query)
            sec = time.perf_counter() - start
            expected = (
                (vals[0] if parents[rank - 1] == left else vals[3])
                if i == 0
                else vals[1]
            )
            if actual != expected:
                raise ValueError(query)
            results.append(
                dict(
                    edition=edition,
                    revision=tip,
                    parents=parents,
                    query=query,
                    actual=actual,
                    reference=expected,
                    seconds=sec,
                )
            )
    return dict(id=f"git-{seed}", files=files, rows=results)


def sql_world(seed):
    rng = random.Random("p1-sql-" + str(seed))
    accounts = rng.sample(("Ash", "Birch", "Cedar", "Elm", "Larch", "Oak"), 2)
    orig = rng.sample(range(1, 9), 2)
    delta = rng.choice((-3, -2, -1, 1, 2, 3))
    rows = []
    for keep in (False, True):
        commands = []
        with sqlite3.connect(":memory:") as db:
            db.set_trace_callback(commands.append)
            db.execute(
                "CREATE TABLE stock (store TEXT PRIMARY KEY, units INTEGER NOT NULL)"
            )
            db.executemany("INSERT INTO stock VALUES (?,?)", zip(accounts, orig))
            db.execute("SAVEPOINT correction")
            db.execute(
                "UPDATE stock SET units=units+? WHERE store=?", (delta, accounts[0])
            )
            if not keep:
                db.execute("ROLLBACK TO correction")
            db.execute("RELEASE correction")
            for i, n in enumerate(accounts):
                start = time.perf_counter()
                actual = db.execute(
                    "SELECT units FROM stock WHERE store=?", (n,)
                ).fetchone()[0]
                sec = time.perf_counter() - start
                expected = orig[i] + (delta if keep and i == 0 else 0)
                if actual != expected:
                    raise ValueError(commands)
                rows.append(
                    dict(
                        keep=keep,
                        store=n,
                        actual=actual,
                        reference=expected,
                        seconds=sec,
                        commands=commands[:],
                    )
                )
    return dict(id=f"sqlite-{seed}", rows=rows)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        git = []
        for i in range(8):
            path = Path(tmp) / str(i)
            path.mkdir()
            git.append(git_world(path, i))
    sql = [sql_world(i) for i in range(64)]
    save(
        OUT / "transfer-reference.json",
        dict(
            git=git,
            sqlite=sql,
            git_version=subprocess.check_output(
                ["git", "--version"], text=True
            ).strip(),
            sqlite_version=sqlite3.sqlite_version,
        ),
    )


if __name__ == "__main__":
    main()
