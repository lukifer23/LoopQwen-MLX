"""Pinned Wasmtime host for the LoopQwen world verifier.

No guest filesystem, network or clock imports. The module has no imports at all;
the host supplies bounded linear memory, fuel and a wall-clock epoch deadline.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from wasmtime import Config, Engine, Linker, Module, Store, Trap

WASM = Path(__file__).resolve().parents[2] / "verifier" / "loopqwen_world_verifier.wasm"
INPUT_CAP = 64 * 1024
OUTPUT_CAP = 256 * 1024
MEMORY_CAP = 64 * 1024 * 1024
FUEL = 50_000_000
WALL_SECONDS = 2.0


class VerifierError(RuntimeError):
    pass


def module_hash():
    return hashlib.sha256(WASM.read_bytes()).hexdigest()


class Verifier:
    def __init__(self, path=WASM, *, fuel=FUEL, wall=WALL_SECONDS, memory=MEMORY_CAP):
        path = Path(path)
        if not path.is_file():
            raise VerifierError("Build the verifier first: cargo build --release --target wasm32-unknown-unknown")
        self.path = path
        self.fuel = fuel
        self.wall = wall
        self.config = Config()
        self.config.consume_fuel = True
        self.config.epoch_interruption = True
        self.engine = Engine(self.config)
        self.module = Module.from_file(self.engine, str(path))
        imports = [(item.module, item.name) for item in self.module.imports]
        if imports:
            raise VerifierError(f"Verifier must not import host functions: {imports}")
        self.store = Store(self.engine)
        self.store.set_limits(memory_size=memory)
        self.store.set_fuel(fuel)
        self.store.set_epoch_deadline(1 << 40)
        self.linker = Linker(self.engine)
        self.instance = self.linker.instantiate(self.store, self.module)
        self.exports = self.instance.exports(self.store)
        self.memory = self.exports["memory"]
        self.alloc = self.exports["qv_alloc"]
        self.free = self.exports["qv_free"]
        self.run = self.exports["qv_run"]
        self.version = self.exports["qv_version"](self.store)

    def _watchdog(self):
        self.engine.increment_epoch()

    def call(self, request, *, fuel=None, wall=None):
        import json

        return self.call_bytes(
            json.dumps(request, separators=(",", ":")).encode(), fuel=fuel, wall=wall
        )

    def call_bytes(self, payload, *, fuel=None, wall=None):
        import json

        if len(payload) > INPUT_CAP:
            return {"ok": False, "error": "E_BUDGET", "detail": "input too large"}
        self.store.set_fuel(fuel or self.fuel)
        self.store.set_epoch_deadline(1)
        pointer = self.alloc(self.store, len(payload))
        output = self.alloc(self.store, OUTPUT_CAP)
        try:
            self.memory.write(self.store, payload, pointer)
            timer = threading.Timer(wall or self.wall, self._watchdog)
            timer.start()
            try:
                written = self.run(self.store, pointer, len(payload), output, OUTPUT_CAP)
            except Trap as error:
                text = str(error)
                return {
                    "ok": False,
                    "error": "E_BUDGET" if "fuel" in text.lower() else "E_WALL",
                    "detail": text,
                }
            finally:
                timer.cancel()
            if written < 0:
                return {
                    "ok": False,
                    "error": {
                        -1: "E_JSON",
                        -2: "E_SCHEMA",
                        -3: "E_ILLEGAL",
                        -4: "E_RANGE",
                        -5: "E_BUDGET",
                        -6: "E_OUTPUT",
                    }.get(written, "E_INTERNAL"),
                    "detail": f"guest status {written}",
                }
            data = self.memory.read(self.store, output, output + written)
            result = json.loads(data)
            result.setdefault("fuel_remaining", self.store.get_fuel())
            return result
        finally:
            try:
                self.store.set_fuel(self.fuel)
                self.free(self.store, pointer, len(payload))
                self.free(self.store, output, OUTPUT_CAP)
            except Trap:
                pass

    def validate(self, instance):
        return self.call({"op": "validate", "instance": instance})

    def step(self, instance):
        return self.call({"op": "step", "instance": instance})

    def check(self, instance, answer):
        return self.call({"op": "check", "instance": instance, "answer": answer})

    def identity(self):
        from importlib.metadata import version

        return {
            "module_sha256": module_hash(),
            "module_bytes": self.path.stat().st_size,
            "wasmtime": version("wasmtime"),
            "abi_version": self.version,
            "fuel": self.fuel,
            "wall_seconds": self.wall,
            "memory_bytes": MEMORY_CAP,
            "input_cap": INPUT_CAP,
            "output_cap": OUTPUT_CAP,
            "imports": [],
        }
