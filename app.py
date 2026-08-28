from flask import Flask, request, jsonify
import hashlib
import json
import threading

app = Flask(__name__)

# ---------------------------------------------------------
# Fixed DAG
# ---------------------------------------------------------

DAG = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

PARENT = {
    "verify_data": None,
    "prepare": "verify_data",
    "train": "prepare",
    "evaluate": "train",
    "register": "evaluate",
    "publish": "register",
}

# ---------------------------------------------------------
# Required inputs
# ---------------------------------------------------------

REQUIRED_INPUTS = [
    "generation",
    "checksum",
    "canonicalData",
    "prepareCode",
    "prepareConfig",
    "trainCode",
    "trainConfig",
    "runtime",
    "evaluateCode",
    "evaluateConfig",
    "schemaDigest",
    "publishConfig",
]

# Inputs used by each node when constructing its cache key.
INPUT_DEPENDENCIES = {
    "verify_data": [
        "generation",
        "checksum",
    ],
    "prepare": [
        "canonicalData",
        "prepareCode",
        "prepareConfig",
    ],
    "train": [
        "prepareArtifact",
        "trainCode",
        "trainConfig",
        "runtime",
    ],
    "evaluate": [
        "trainArtifact",
        "canonicalData",
        "evaluateCode",
        "evaluateConfig",
    ],
    "register": [
        "evaluateArtifact",
        "schemaDigest",
    ],
    "publish": [
        "registerArtifact",
        "publishConfig",
    ],
}

# ---------------------------------------------------------
# Global persistent state
#
# state[session] contains everything belonging to that session.
# ---------------------------------------------------------

state = {}

lock = threading.RLock()


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def compact_json(value):
    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def sha256_json_array(values):
    data = compact_json(values).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def is_safe_integer(value):
    # JSON numbers represented by Python ints are exact.
    # Safe JS integer range:
    # 1 ... 2^53 - 1
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= (2**53 - 1)
    )


def is_non_empty_string(value):
    return isinstance(value, str) and len(value) > 0


def canonical_request_inputs(inputs):
    """
    Inputs are compared using compact canonical JSON.

    sort_keys=True makes object key ordering irrelevant while
    preserving array order.
    """
    return json.dumps(
        inputs,
        separators=(",", ":"),
        ensure_ascii=False,
        sort_keys=True,
    )


def make_event_canonical(event):
    return json.dumps(
        event,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def valid_digest(value):
    return (
        isinstance(value, str)
        and len(value) > 0
    )


def receipt_for(node, key):
    return f"receipt:{node}:{key}"


def node_key(session_state, node):
    """
    Calculate the content-addressed key for a node.

    A node is only keyable if all of its dependencies are available.
    """

    inputs = session_state["inputs"]

    if node == "verify_data":
        return sha256_json_array([
            inputs["generation"],
            inputs["checksum"],
        ])

    if node == "prepare":
        verify_artifact = session_state["artifacts"].get("verify_data")
        if verify_artifact is None:
            return None

        return sha256_json_array([
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ])

    if node == "train":
        prepare_artifact = session_state["artifacts"].get("prepare")
        if prepare_artifact is None:
            return None

        return sha256_json_array([
            prepare_artifact,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ])

    if node == "evaluate":
        train_artifact = session_state["artifacts"].get("train")
        if train_artifact is None:
            return None

        return sha256_json_array([
            train_artifact,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ])

    if node == "register":
        evaluate_artifact = session_state["artifacts"].get("evaluate")
        if evaluate_artifact is None:
            return None

        return sha256_json_array([
            evaluate_artifact,
            inputs["schemaDigest"],
        ])

    if node == "publish":
        register_artifact = session_state["artifacts"].get("register")
        if register_artifact is None:
            return None

        return sha256_json_array([
            register_artifact,
            inputs["publishConfig"],
        ])

    return None


def dependency_digests(session_state, node, key):
    """
    Response dependencyDigests.

    Contains named inputs plus cacheKey.
    """

    inputs = session_state["inputs"]
    result = {}

    if node == "verify_data":
        result["generation"] = inputs["generation"]
        result["checksum"] = inputs["checksum"]

    elif node == "prepare":
        result["canonicalData"] = inputs["canonicalData"]
        result["prepareCode"] = inputs["prepareCode"]
        result["prepareConfig"] = inputs["prepareConfig"]

    elif node == "train":
        result["prepareArtifact"] = session_state["artifacts"]["prepare"]
        result["trainCode"] = inputs["trainCode"]
        result["trainConfig"] = inputs["trainConfig"]
        result["runtime"] = inputs["runtime"]

    elif node == "evaluate":
        result["trainArtifact"] = session_state["artifacts"]["train"]
        result["canonicalData"] = inputs["canonicalData"]
        result["evaluateCode"] = inputs["evaluateCode"]
        result["evaluateConfig"] = inputs["evaluateConfig"]

    elif node == "register":
        result["evaluateArtifact"] = session_state["artifacts"]["evaluate"]
        result["schemaDigest"] = inputs["schemaDigest"]

    elif node == "publish":
        result["registerArtifact"] = session_state["artifacts"]["register"]
        result["publishConfig"] = inputs["publishConfig"]

    result["cacheKey"] = key

    return result


# ---------------------------------------------------------
# Session creation
# ---------------------------------------------------------

def create_session(revision, inputs, input_fingerprint):
    return {
        "revision": revision,
        "inputs": dict(inputs),

        # Detects same revision with different inputs.
        "inputFingerprint": input_fingerprint,

        # Current state for each node.
        #
        # None
        # started
        # retryable_failed
        # succeeded
        # terminal_failed
        "nodes": {
            node: {
                "status": None,
                "attempt": None,
                "key": None,
                "artifactDigest": None,
                "startEventId": None,
                "successEventId": None,
            }
            for node in DAG
        },

        # Artifact made available by the current successful node.
        "artifacts": {},

        # Successful content-addressed cache.
        #
        # cache[node][key] = {
        #     artifactDigest,
        #     eventId
        # }
        "cache": {
            node: {}
            for node in DAG
        },

        # Event ID -> canonical event JSON
        "eventIds": {},

        # Permanently bound successful evidence:
        #
        # evidence[node][key] = {
        #     artifactDigest,
        #     eventId
        # }
        "evidence": {
            node: {}
            for node in DAG
        },
    }


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

def validate_request(body):
    if not isinstance(body, dict):
        return False

    session = body.get("session")

    if not is_non_empty_string(session):
        return False

    revision = body.get("revision")

    if not is_safe_integer(revision):
        return False

    inputs = body.get("inputs")

    if not isinstance(inputs, dict):
        return False

    for name in REQUIRED_INPUTS:
        if not is_non_empty_string(inputs.get(name)):
            return False

    events = body.get("events")

    if not isinstance(events, list):
        return False

    return True


def validate_event(event):
    if not isinstance(event, dict):
        return False

    required = [
        "eventId",
        "revision",
        "node",
        "attempt",
        "status",
        "key",
        "artifactDigest",
        "receiptId",
    ]

    # Exactly the eight fields.
    if set(event.keys()) != set(required):
        return False

    if not is_non_empty_string(event["eventId"]):
        return False

    if not is_safe_integer(event["revision"]):
        return False

    if event["node"] not in DAG:
        return False

    if not is_safe_integer(event["attempt"]):
        return False

    if event["status"] not in {
        "started",
        "succeeded",
        "retryable_failed",
        "terminal_failed",
    }:
        return False

    # Success requires artifact.
    if event["status"] == "succeeded":
        if not valid_digest(event["artifactDigest"]):
            return False

    # Every other status requires null artifact.
    else:
        if event["artifactDigest"] is not None:
            return False

    # Register/publish success requires receipt.
    if (
        event["status"] == "succeeded"
        and event["node"] in {"register", "publish"}
    ):
        if not is_non_empty_string(event["receiptId"]):
            return False

    # All other events require null receipt.
    else:
        if event["receiptId"] is not None:
            return False

    # key must be non-empty for a usable event.
    if not is_non_empty_string(event["key"]):
        return False

    return True


# ---------------------------------------------------------
# Transaction snapshot
# ---------------------------------------------------------

def deep_copy_state(value):
    return json.loads(json.dumps(value))


# ---------------------------------------------------------
# Event processing
# ---------------------------------------------------------

def process_event(session_state, event):
    """
    Returns:

        "accepted"
        "ignored"

    or raises a conflict code.
    """

    event_id = event["eventId"]
    event_json = make_event_canonical(event)

    # -----------------------------------------------------
    # Global event-ID replay/conflict
    # -----------------------------------------------------

    if event_id in session_state["eventIds"]:

        previous = session_state["eventIds"][event_id]

        if previous == event_json:
            # Exact replay.
            return "ignored"

        raise ValueError("EVENT_ID_CONFLICT")

    # -----------------------------------------------------
    # Wrong revision is ignored.
    # -----------------------------------------------------

    if event["revision"] != session_state["revision"]:
        return "ignored"

    node = event["node"]

    # -----------------------------------------------------
    # Determine current key.
    # -----------------------------------------------------

    current_key = node_key(session_state, node)

    # Wrong/unavailable key is ignored.
    if current_key is None:
        return "ignored"

    if event["key"] != current_key:
        return "ignored"

    # -----------------------------------------------------
    # Validate event semantics.
    # -----------------------------------------------------

    if not validate_event(event):
        return "ignored"

    current = session_state["nodes"][node]

    current_status = current["status"]
    current_attempt = current["attempt"]

    status = event["status"]
    attempt = event["attempt"]

    # -----------------------------------------------------
    # Successful cache/evidence already exists.
    # -----------------------------------------------------

    evidence = session_state["evidence"][node].get(current_key)

    if evidence is not None:

        if status == "succeeded":
            if event["artifactDigest"] != evidence["artifactDigest"]:
                raise ValueError("EVIDENCE_CONFLICT")

            # Same evidence with a new event is a status conflict.
            raise ValueError("STATUS_CONFLICT")

        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # No current state.
    # -----------------------------------------------------

    if current_status is None:

        if status == "started" and attempt == 1:
            current["status"] = "started"
            current["attempt"] = attempt
            current["key"] = current_key
            current["startEventId"] = event_id

            session_state["eventIds"][event_id] = event_json

            return "accepted"

        # Completion or attempt > 1 without start.
        session_state["eventIds"][event_id] = event_json
        return "ignored"

    # -----------------------------------------------------
    # started(n)
    # -----------------------------------------------------

    if current_status == "started":

        if attempt < current_attempt:
            session_state["eventIds"][event_id] = event_json
            return "ignored"

        if (
            status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
            and attempt == current_attempt
        ):
            if status == "succeeded":

                current["status"] = "succeeded"
                current["artifactDigest"] = event["artifactDigest"]
                current["key"] = current_key
                current["successEventId"] = event_id

                session_state["artifacts"][node] = event["artifactDigest"]

                # Immutable successful evidence.
                session_state["evidence"][node][current_key] = {
                    "artifactDigest": event["artifactDigest"],
                    "eventId": event_id,
                }

                # Content-addressed cache.
                session_state["cache"][node][current_key] = {
                    "artifactDigest": event["artifactDigest"],
                    "eventId": event_id,
                }

            elif status == "retryable_failed":
                current["status"] = "retryable_failed"
                current["key"] = current_key

            else:
                current["status"] = "terminal_failed"
                current["key"] = current_key

            session_state["eventIds"][event_id] = event_json
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # retryable_failed(n)
    # -----------------------------------------------------

    if current_status == "retryable_failed":

        if attempt < current_attempt:
            session_state["eventIds"][event_id] = event_json
            return "ignored"

        if status == "started" and attempt == current_attempt + 1:

            current["status"] = "started"
            current["attempt"] = attempt
            current["key"] = current_key
            current["startEventId"] = event_id

            session_state["eventIds"][event_id] = event_json
            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # terminal_failed
    # -----------------------------------------------------

    if current_status == "terminal_failed":
        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # succeeded
    # -----------------------------------------------------

    if current_status == "succeeded":
        raise ValueError("STATUS_CONFLICT")

    raise ValueError("STATUS_CONFLICT")


# ---------------------------------------------------------
# Response construction
# ---------------------------------------------------------

def build_nodes_response(session_state):
    result = []

    # First calculate keys as state can make downstream nodes ready.
    for node in DAG:

        current = session_state["nodes"][node]
        key = node_key(session_state, node)

        dependency = PARENT[node]

        # ---------------------------------------------
        # Dependency unavailable
        # ---------------------------------------------

        if dependency is not None:

            parent_state = session_state["nodes"][dependency]

            if parent_state["status"] == "terminal_failed":

                result.append({
                    "node": node,
                    "action": "block",
                    "reasonCodes": ["UPSTREAM_TERMINAL"],
                    "dependencyDigests": {},
                    "triggeringEventIds": [],
                })
                continue

            if parent_state["status"] != "succeeded":

                triggering = []

                if parent_state["startEventId"] is not None:
                    triggering.append(parent_state["startEventId"])

                result.append({
                    "node": node,
                    "action": "block",
                    "reasonCodes": ["UPSTREAM_PENDING"],
                    "dependencyDigests": {},
                    "triggeringEventIds": triggering,
                })
                continue

        # ---------------------------------------------
        # If no key, it is blocked.
        # ---------------------------------------------

        if key is None:
            result.append({
                "node": node,
                "action": "block",
                "reasonCodes": ["UPSTREAM_PENDING"],
                "dependencyDigests": {},
                "triggeringEventIds": [],
            })
            continue

        # ---------------------------------------------
        # Cached successful content.
        # ---------------------------------------------

        cache_entry = session_state["cache"][node].get(key)

        if cache_entry is not None:

            result.append({
                "node": node,
                "action": "reuse",
                "reasonCodes": ["CACHE_HIT"],
                "dependencyDigests": dependency_digests(
                    session_state,
                    node,
                    key,
                ),
                "triggeringEventIds": [
                    cache_entry["eventId"]
                ],
            })

            continue

        # ---------------------------------------------
        # Current running state.
        # ---------------------------------------------

        if (
            current["status"] == "started"
            and current["key"] == key
        ):

            result.append({
                "node": node,
                "action": "block",
                "reasonCodes": ["RUNNING"],
                "dependencyDigests": dependency_digests(
                    session_state,
                    node,
                    key,
                ),
                "triggeringEventIds": [
                    current["startEventId"]
                ],
            })

            continue

        # ---------------------------------------------
        # Terminal failure.
        # ---------------------------------------------

        if (
            current["status"] == "terminal_failed"
            and current["key"] == key
        ):

            result.append({
                "node": node,
                "action": "block",
                "reasonCodes": ["TERMINAL_FAILURE"],
                "dependencyDigests": dependency_digests(
                    session_state,
                    node,
                    key,
                ),
                "triggeringEventIds": [],
            })

            continue

        # ---------------------------------------------
        # Retryable failure.
        # ---------------------------------------------

        if (
            current["status"] == "retryable_failed"
            and current["key"] == key
        ):

            result.append({
                "node": node,
                "action": "rerun",
                "reasonCodes": ["RETRYABLE_FAILURE"],
                "dependencyDigests": dependency_digests(
                    session_state,
                    node,
                    key,
                ),
                "triggeringEventIds": [],
            })

            continue

        # ---------------------------------------------
        # Ready, no cache.
        # ---------------------------------------------

        result.append({
            "node": node,
            "action": "rerun",
            "reasonCodes": ["CACHE_MISS"],
            "dependencyDigests": dependency_digests(
                session_state,
                node,
                key,
            ),
            "triggeringEventIds": [],
        })

    return result


# ---------------------------------------------------------
# POST /pipeline
# ---------------------------------------------------------

@app.route("/pipeline", methods=["POST"])
def pipeline():

    # -----------------------------------------------------
    # JSON request
    # -----------------------------------------------------

    if not request.is_json:
        return jsonify({
            "error": "INVALID_REQUEST"
        }), 409

    try:
        body = request.get_json()
    except Exception:
        return jsonify({
            "error": "INVALID_REQUEST"
        }), 409

    if not validate_request(body):
        return jsonify({
            "error": "INVALID_REQUEST"
        }), 409

    session = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    input_fingerprint = canonical_request_inputs(inputs)

    with lock:

        # -------------------------------------------------
        # Existing session
        # -------------------------------------------------

        if session in state:

            current_session = state[session]

            # New revision.
            if revision > current_session["revision"]:

                # New revision replaces inputs and clears
                # attempt/terminal state.
                #
                # Successful cache entries remain.
                new_session = create_session(
                    revision,
                    inputs,
                    input_fingerprint,
                )

                # Preserve successful content-addressed cache.
                new_session["cache"] = deep_copy_state(
                    current_session["cache"]
                )

                # Preserve immutable evidence.
                new_session["evidence"] = deep_copy_state(
                    current_session["evidence"]
                )

                # Event IDs are revision/session scoped state,
                # so old revision IDs should not be replayed
                # into the new revision.
                state[session] = new_session

            # Older revision.
            elif revision < current_session["revision"]:

                # The request itself is stale. Its events are
                # simply ignored.
                return jsonify({
                    "revision": current_session["revision"],
                    "acceptedEventIds": [],
                    "ignoredEventIds": [
                        event.get("eventId")
                        for event in events
                        if isinstance(event, dict)
                        and is_non_empty_string(event.get("eventId"))
                    ],
                    "nodes": build_nodes_response(
                        current_session
                    ),
                })

            # Same revision.
            else:

                if (
                    current_session["inputFingerprint"]
                    != input_fingerprint
                ):
                    return jsonify({
                        "error": "REVISION_CONFLICT"
                    }), 409

        # -------------------------------------------------
        # New session.
        # -------------------------------------------------

        else:

            state[session] = create_session(
                revision,
                inputs,
                input_fingerprint,
            )

        session_state = state[session]

        # -------------------------------------------------
        # Atomic batch processing.
        # -------------------------------------------------

        snapshot = deep_copy_state(session_state)

        accepted = []
        ignored = []

        try:

            for event in events:

                # Invalid event structure is ignored.
                if not validate_event(event):

                    if (
                        isinstance(event, dict)
                        and is_non_empty_string(
                            event.get("eventId")
                        )
                    ):
                        ignored.append(event["eventId"])

                    continue

                result = process_event(
                    session_state,
                    event,
                )

                if result == "accepted":
                    accepted.append(event["eventId"])

                else:
                    ignored.append(event["eventId"])

        except ValueError as exc:

            # Rollback the entire batch.
            state[session] = snapshot

            return jsonify({
                "error": str(exc)
            }), 409

        # -------------------------------------------------
        # Final response.
        # -------------------------------------------------

        return jsonify({
            "revision": session_state["revision"],
            "acceptedEventIds": accepted,
            "ignoredEventIds": ignored,
            "nodes": build_nodes_response(session_state),
        })


# ---------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------

@app.route("/", methods=["GET"])
def health():
    return "pipeline controller running", 200


# ---------------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=8000,
        threaded=True,
    )
