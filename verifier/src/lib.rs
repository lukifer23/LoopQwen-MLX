//! Deterministic verifier for the three LoopQwen v2.1 worlds.
//!
//! No filesystem, network or clock access. Integer state only. The host supplies
//! bounded input and output buffers and enforces fuel, memory and wall time.

use serde_json::{json, Value};
use std::mem;

const MAX_INPUT: usize = 64 * 1024;
const MAX_TRANSITIONS: usize = 6;
const ERR_JSON: i32 = -1;
const ERR_SCHEMA: i32 = -2;
const ERR_ILLEGAL: i32 = -3;
const ERR_RANGE: i32 = -4;
const ERR_BUDGET: i32 = -5;
const ERR_OUTPUT: i32 = -6;

fn code(name: &str) -> i32 {
    match name {
        "E_JSON" => ERR_JSON,
        "E_SCHEMA" => ERR_SCHEMA,
        "E_ILLEGAL" => ERR_ILLEGAL,
        "E_RANGE" => ERR_RANGE,
        "E_BUDGET" => ERR_BUDGET,
        "E_OUTPUT" => ERR_OUTPUT,
        _ => ERR_SCHEMA,
    }
}

fn fail(name: &str, detail: &str) -> Value {
    json!({"ok": false, "error": name, "code": code(name), "detail": detail})
}

fn int(value: &Value, key: &str, low: i64, high: i64) -> Result<i64, Value> {
    let raw = value
        .get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| fail("E_SCHEMA", &format!("missing integer {key}")))?;
    if raw < low || raw > high {
        return Err(fail("E_RANGE", &format!("{key} outside [{low},{high}]")));
    }
    Ok(raw)
}

fn array<'a>(value: &'a Value, key: &str) -> Result<&'a Vec<Value>, Value> {
    value
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| fail("E_SCHEMA", &format!("missing array {key}")))
}

fn transitions(instance: &Value) -> Result<usize, Value> {
    let moves = array(instance, "moves")?;
    if moves.is_empty() || moves.len() > MAX_TRANSITIONS {
        return Err(fail("E_BUDGET", "transition count outside 1..6"));
    }
    Ok(moves.len())
}

// ---------------------------------------------------------------- routing

struct Routing {
    nodes: Vec<String>,
    edges: Vec<(usize, usize, usize)>,
    start: usize,
    legs: Vec<usize>,
}

fn routing(instance: &Value) -> Result<Routing, Value> {
    let nodes: Vec<String> = array(instance, "nodes")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| fail("E_SCHEMA", "node label must be a string"))
        })
        .collect::<Result<_, _>>()?;
    if !(2..=16).contains(&nodes.len()) {
        return Err(fail("E_RANGE", "routing needs 2..16 nodes"));
    }
    let mut seen = std::collections::BTreeSet::new();
    for node in &nodes {
        if node.is_empty() || node.len() > 12 || !seen.insert(node.clone()) {
            return Err(fail("E_SCHEMA", "node labels must be unique and bounded"));
        }
    }
    let mut edges = Vec::new();
    for edge in array(instance, "edges")? {
        let from = int(edge, "from", 0, nodes.len() as i64 - 1)? as usize;
        let on = int(edge, "on", 0, 3)? as usize;
        let to = int(edge, "to", 0, nodes.len() as i64 - 1)? as usize;
        edges.push((from, on, to));
    }
    let mut keys = std::collections::BTreeSet::new();
    for (from, on, _) in &edges {
        if !keys.insert((*from, *on)) {
            return Err(fail("E_SCHEMA", "duplicate conditional edge"));
        }
    }
    let start = int(instance, "start", 0, nodes.len() as i64 - 1)? as usize;
    let legs = array(instance, "moves")?
        .iter()
        .map(|v| {
            v.as_i64()
                .filter(|x| (0..=3).contains(x))
                .map(|x| x as usize)
                .ok_or_else(|| fail("E_SCHEMA", "leg must be a condition index 0..3"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if legs.is_empty() || legs.len() > MAX_TRANSITIONS {
        return Err(fail("E_BUDGET", "transition count outside 1..6"));
    }
    Ok(Routing {
        nodes,
        edges,
        start,
        legs,
    })
}

fn routing_step(route: &Routing) -> Result<Value, Value> {
    let mut node = route.start;
    let mut states = Vec::new();
    for leg in &route.legs {
        let next = route
            .edges
            .iter()
            .find(|(from, on, _)| *from == node && on == leg)
            .map(|(_, _, to)| *to)
            .ok_or_else(|| fail("E_ILLEGAL", "no legal edge for the requested leg"))?;
        node = next;
        states.push(json!({"node": node}));
    }
    Ok(json!({
        "ok": true,
        "family": "routing",
        "states": states,
        "endpoint": {"node": node, "label": route.nodes[node]},
    }))
}

// ---------------------------------------------------------------- ledger

struct Ledger {
    stock: [i64; 3],
    price: [i64; 3],
    moves: Vec<(String, usize, i64)>,
}

fn ledger(instance: &Value) -> Result<Ledger, Value> {
    let items = array(instance, "items")?;
    if items.len() != 3 {
        return Err(fail("E_SCHEMA", "ledger needs exactly three items"));
    }
    let mut stock = [0i64; 3];
    let mut price = [0i64; 3];
    let mut names = std::collections::BTreeSet::new();
    for (index, item) in items.iter().enumerate() {
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| fail("E_SCHEMA", "item name required"))?;
        if name.is_empty() || name.len() > 12 || !names.insert(name.to_string()) {
            return Err(fail("E_SCHEMA", "item names must be unique and bounded"));
        }
        stock[index] = int(item, "stock", 0, 40)?;
        price[index] = int(item, "price", 1, 20)?;
    }
    let mut moves = Vec::new();
    for move_ in array(instance, "moves")? {
        let kind = move_
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| fail("E_SCHEMA", "operation kind required"))?;
        if !matches!(kind, "receive" | "ship" | "discount" | "split") {
            return Err(fail("E_SCHEMA", "unknown ledger operation"));
        }
        let item = int(move_, "item", 0, 2)? as usize;
        let value = int(move_, "value", 1, 50)?;
        moves.push((kind.to_string(), item, value));
    }
    if moves.is_empty() || moves.len() > MAX_TRANSITIONS {
        return Err(fail("E_BUDGET", "transition count outside 1..6"));
    }
    Ok(Ledger {
        stock,
        price,
        moves,
    })
}

fn ledger_total(stock: &[i64; 3], price: &[i64; 3]) -> i64 {
    stock[0] * price[0] + stock[1] * price[1] + stock[2] * price[2]
}

fn ledger_step(ledger: &Ledger) -> Result<Value, Value> {
    let mut stock = ledger.stock;
    let mut price = ledger.price;
    let mut states = Vec::new();
    for (kind, item, value) in &ledger.moves {
        match kind.as_str() {
            "receive" => {
                if stock[*item] + value > 40 {
                    return Err(fail("E_RANGE", "receive exceeds stock cap"));
                }
                stock[*item] += value;
            }
            "ship" => {
                if stock[*item] < *value {
                    return Err(fail("E_ILLEGAL", "ship exceeds available stock"));
                }
                stock[*item] -= value;
            }
            "discount" => {
                if !matches!(*value, 10 | 20 | 25 | 50) {
                    return Err(fail("E_RANGE", "discount must be 10, 20, 25 or 50"));
                }
                price[*item] = price[*item] * (100 - value) / 100;
                if price[*item] < 1 {
                    return Err(fail("E_RANGE", "discount leaves a nonpositive price"));
                }
            }
            "split" => {
                if !(2..=4).contains(value) {
                    return Err(fail("E_RANGE", "split needs 2..4 branches"));
                }
                if stock[*item] % value != 0 {
                    return Err(fail("E_ILLEGAL", "split is not exact"));
                }
                stock[*item] /= value;
            }
            _ => return Err(fail("E_SCHEMA", "unknown ledger operation")),
        }
        states.push(json!({
            "stock": stock,
            "price": price,
            "total": ledger_total(&stock, &price),
        }));
    }
    Ok(json!({
        "ok": true,
        "family": "ledger",
        "states": states,
        "endpoint": {
            "stock": stock,
            "price": price,
            "total": ledger_total(&stock, &price),
        },
    }))
}

// ----------------------------------------------------------------- power

struct Power {
    capacity: [i64; 4],
    demand: [i64; 4],
    moves: Vec<(String, usize, usize, i64)>,
}

fn power(instance: &Value) -> Result<Power, Value> {
    let entities = array(instance, "entities")?;
    if entities.len() != 4 {
        return Err(fail("E_SCHEMA", "power needs exactly four entities"));
    }
    let mut capacity = [0i64; 4];
    let mut demand = [0i64; 4];
    let mut names = std::collections::BTreeSet::new();
    for (index, entity) in entities.iter().enumerate() {
        let name = entity
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| fail("E_SCHEMA", "entity name required"))?;
        if name.is_empty() || name.len() > 12 || !names.insert(name.to_string()) {
            return Err(fail("E_SCHEMA", "entity names must be unique and bounded"));
        }
        capacity[index] = int(entity, "capacity", 0, 20)?;
        demand[index] = int(entity, "demand", 0, 10)?;
        if demand[index] > capacity[index] {
            return Err(fail("E_RANGE", "demand exceeds capacity"));
        }
    }
    let mut moves = Vec::new();
    for move_ in array(instance, "moves")? {
        let kind = move_
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| fail("E_SCHEMA", "operation kind required"))?;
        if !matches!(kind, "assign" | "shift" | "verify") {
            return Err(fail("E_SCHEMA", "unknown power operation"));
        }
        let from = int(move_, "from", 0, 3)? as usize;
        let to = int(move_, "to", 0, 3)? as usize;
        let amount = int(move_, "amount", 0, 10)?;
        moves.push((kind.to_string(), from, to, amount));
    }
    if moves.is_empty() || moves.len() > MAX_TRANSITIONS {
        return Err(fail("E_BUDGET", "transition count outside 1..6"));
    }
    Ok(Power {
        capacity,
        demand,
        moves,
    })
}

fn power_ok(allocation: &[i64; 4], capacity: &[i64; 4], demand: &[i64; 4], unassigned: i64) -> bool {
    unassigned == 0
        && (0..4).all(|i| allocation[i] == demand[i] && allocation[i] <= capacity[i])
}

fn power_step(power: &Power) -> Result<Value, Value> {
    let mut allocation = [0i64; 4];
    let mut unassigned: i64 = power.demand.iter().sum();
    let mut states = Vec::new();
    for (kind, from, to, amount) in &power.moves {
        match kind.as_str() {
            "assign" => {
                if *amount <= 0 || allocation[*from] + amount > power.demand[*from] {
                    return Err(fail("E_ILLEGAL", "assign exceeds remaining demand"));
                }
                if allocation[*from] + amount > power.capacity[*from] {
                    return Err(fail("E_ILLEGAL", "assign exceeds capacity"));
                }
                if unassigned < *amount {
                    return Err(fail("E_ILLEGAL", "assign exceeds unassigned demand"));
                }
                allocation[*from] += amount;
                unassigned -= amount;
            }
            "shift" => {
                if *amount <= 0 || from == to {
                    return Err(fail("E_ILLEGAL", "shift needs a distinct target and positive amount"));
                }
                if allocation[*from] < *amount {
                    return Err(fail("E_ILLEGAL", "shift exceeds the source allocation"));
                }
                if allocation[*to] + amount > power.capacity[*to] {
                    return Err(fail("E_ILLEGAL", "shift exceeds the target capacity"));
                }
                allocation[*from] -= amount;
                allocation[*to] += amount;
            }
            "verify" => {}
            _ => return Err(fail("E_SCHEMA", "unknown power operation")),
        }
        states.push(json!({
            "allocation": allocation,
            "unassigned": unassigned,
            "feasible": power_ok(&allocation, &power.capacity, &power.demand, unassigned),
        }));
    }
    Ok(json!({
        "ok": true,
        "family": "power",
        "states": states,
        "endpoint": {
            "allocation": allocation,
            "unassigned": unassigned,
            "feasible": power_ok(&allocation, &power.capacity, &power.demand, unassigned),
        },
    }))
}

// ------------------------------------------------------------- dispatch

fn run(instance: &Value) -> Value {
    let family = match instance.get("family").and_then(Value::as_str) {
        Some(value) => value,
        None => return fail("E_SCHEMA", "family required"),
    };
    let result = match family {
        "routing" => routing(instance).and_then(|value| routing_step(&value)),
        "ledger" => ledger(instance).and_then(|value| ledger_step(&value)),
        "power" => power(instance).and_then(|value| power_step(&value)),
        _ => Err(fail("E_SCHEMA", "unknown family")),
    };
    match result {
        Ok(mut value) => {
            value["transitions"] = json!(transitions(instance).unwrap_or(0));
            value
        }
        Err(error) => error,
    }
}

fn dispatch(request: &Value) -> Value {
    let op = request
        .get("op")
        .and_then(Value::as_str)
        .unwrap_or("run");
    let instance = match request.get("instance") {
        Some(value) => value,
        None => return fail("E_SCHEMA", "instance required"),
    };
    match op {
        "validate" | "run" => run(instance),
        "step" => run(instance),
        "check" => {
            let mut result = run(instance);
            if result.get("ok").and_then(Value::as_bool) != Some(true) {
                return result;
            }
            let expected = request.get("answer").cloned().unwrap_or(Value::Null);
            let actual = result.get("endpoint").cloned().unwrap_or(Value::Null);
            let matched = match instance.get("family").and_then(Value::as_str) {
                Some("routing") => {
                    expected.get("node").and_then(Value::as_i64)
                        == actual.get("node").and_then(Value::as_i64)
                }
                Some("ledger") => {
                    expected.get("stock") == actual.get("stock")
                        && expected.get("price") == actual.get("price")
                        && expected.get("total") == actual.get("total")
                }
                Some("power") => {
                    expected.get("feasible").and_then(Value::as_bool)
                        == actual.get("feasible").and_then(Value::as_bool)
                        && expected.get("allocation") == actual.get("allocation")
                }
                _ => false,
            };
            result["matched"] = json!(matched);
            result["answer"] = expected;
            result
        }
        _ => fail("E_SCHEMA", "unknown operation"),
    }
}

fn respond(request: &Value) -> (i32, Vec<u8>) {
    let value = dispatch(request);
    let bytes = serde_json::to_vec(&value).unwrap_or_else(|_| {
        br#"{"ok":false,"error":"E_JSON","detail":"serialization failed"}"#.to_vec()
    });
    let status = if value.get("ok").and_then(Value::as_bool) == Some(true) {
        0
    } else {
        value
            .get("code")
            .and_then(Value::as_i64)
            .unwrap_or(ERR_SCHEMA as i64) as i32
    };
    (status, bytes)
}

fn from_slice<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

#[no_mangle]
pub extern "C" fn qv_version() -> i32 {
    1
}

#[no_mangle]
pub extern "C" fn qv_alloc(len: usize) -> *mut u8 {
    if len == 0 || len > MAX_INPUT {
        return std::ptr::null_mut();
    }
    let mut buffer = Vec::<u8>::with_capacity(len);
    let pointer = buffer.as_mut_ptr();
    mem::forget(buffer);
    pointer
}

#[no_mangle]
pub extern "C" fn qv_free(pointer: *mut u8, len: usize) {
    if pointer.is_null() || len == 0 || len > MAX_INPUT {
        return;
    }
    unsafe {
        drop(Vec::from_raw_parts(pointer, 0, len));
    }
}

/// Full JSON request. Returns the response length, or a negative typed error.
#[no_mangle]
pub extern "C" fn qv_run(ptr: *const u8, len: usize, out: *mut u8, cap: usize) -> i32 {
    if ptr.is_null() || len == 0 || len > MAX_INPUT {
        return ERR_BUDGET;
    }
    let request: Value = match serde_json::from_slice(from_slice(ptr, len)) {
        Ok(value) => value,
        Err(_) => return ERR_JSON,
    };
    let (status, bytes) = respond(&request);
    if bytes.len() > cap {
        return ERR_OUTPUT;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
    }
    if status != 0 && request.get("op").and_then(Value::as_str) == Some("status") {
        return status;
    }
    bytes.len() as i32
}

fn status_with_op(ptr: *const u8, len: usize, op: &str) -> i32 {
    if ptr.is_null() || len == 0 || len > MAX_INPUT {
        return ERR_BUDGET;
    }
    let mut request: Value = match serde_json::from_slice(from_slice(ptr, len)) {
        Ok(value) => value,
        Err(_) => return ERR_JSON,
    };
    if let Some(object) = request.as_object_mut() {
        object.insert("op".to_string(), json!(op));
    }
    let value = dispatch(&request);
    match value.get("ok").and_then(Value::as_bool) {
        Some(true) => 0,
        _ => value.get("code").and_then(Value::as_i64).unwrap_or(ERR_SCHEMA as i64) as i32,
    }
}

#[no_mangle]
pub extern "C" fn qv_validate(ptr: *const u8, len: usize) -> i32 {
    status_with_op(ptr, len, "validate")
}

#[no_mangle]
pub extern "C" fn qv_step(ptr: *const u8, len: usize) -> i32 {
    status_with_op(ptr, len, "step")
}

#[no_mangle]
pub extern "C" fn qv_check(ptr: *const u8, len: usize) -> i32 {
    status_with_op(ptr, len, "check")
}
