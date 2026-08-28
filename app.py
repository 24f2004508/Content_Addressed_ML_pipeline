from flask import Flask, request, jsonify
import hashlib
import json
import threading

app = Flask(__name__)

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

MAX_SAFE_INTEGER = 2**53 - 1

# All controller state is isolated by session.
SESSIONS = {}

LOCK = threading.RLock()


# =========================================================
# JSON / hashing helpers
# =========================================================

def compact_json(value):
    return json.dumps(
        value,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def canonical_inputs(inputs):
    """
    Canonical representation used to compare the complete
    inputs object, including extra metadata.

    Object key order does not matter.
    Array order does matter.
    """
    return json.dumps(
        inputs,
        separators=(",", ":"),
        ensure_ascii=False,
        sort_keys=True,
    )


def sha256_array(values):
    """
    Lowercase SHA-256 over UTF-8 compact JSON array.
    """
    raw = compact_json(values).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def safe_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= MAX_SAFE_INTEGER
    )


def nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


# =========================================================
# Session state
# =========================================================

def new_session(revision, inputs):
    return {
        "revision": revision,
        "inputs": dict(inputs),

        # Complete request input fingerprint.
        "inputFingerprint": canonical_inputs(inputs),

        # Current revision's execution state.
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

        # Artifacts explicitly made reusable by the current
        # revision. Cache entries can also provide artifacts.
        "artifacts": {},

        # Successful content-addressed cache.
        #
        # cache[node][key] = {
        #     "artifactDigest": ...,
        #     "eventId": ...
        # }
        "cache": {
            node: {}
            for node in DAG
        },

        # Immutable successful evidence.
        #
        # evidence[node][key] = {
        #     "artifactDigest": ...,
        #     "eventId": ...
        # }
        "evidence": {
            node: {}
            for node in DAG
        },

        # eventId -> exact compact canonical event JSON
        "eventIds": {},
    }


# =========================================================
# Cache / dependency logic
# =========================================================

def current_parent_artifact(session, node):
    """
    Return a reusable parent artifact.

    IMPORTANT:
    A parent is reusable either because:
      1. it succeeded in the current revision, OR
      2. its current content-addressed key has a cache hit.

    This is the key fix for revision cache reuse.
    """

    parent = PARENT[node]

    if parent is None:
        return None

    # First use an explicitly successful current artifact.
    artifact = session["artifacts"].get(parent)

    if artifact is not None:
        return artifact

    # Otherwise calculate the parent's current key.
    parent_key = calculate_key(session, parent)

    if parent_key is None:
        return None

    cache_entry = session["cache"][parent].get(parent_key)

    if cache_entry is not None:
        return cache_entry["artifactDigest"]

    return None


def parent_is_reusable(session, node):
    parent = PARENT[node]

    if parent is None:
        return True

    return current_parent_artifact(session, node) is not None


def calculate_key(session, node):
    """
    Compute the node's content-addressed key.

    The exact arrays are the ones specified by the problem.
    """

    inputs = session["inputs"]

    if node == "verify_data":

        return sha256_array([
            inputs["generation"],
            inputs["checksum"],
        ])

    if node == "prepare":

        # Parent-gated.
        if not parent_is_reusable(session, node):
            return None

        return sha256_array([
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ])

    if node == "train":

        prepare_artifact = current_parent_artifact(session, node)

        if prepare_artifact is None:
            return None

        return sha256_array([
            prepare_artifact,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ])

    if node == "evaluate":

        train_artifact = current_parent_artifact(session, node)

        if train_artifact is None:
            return None

        return sha256_array([
            train_artifact,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ])

    if node == "register":

        evaluate_artifact = current_parent_artifact(session, node)

        if evaluate_artifact is None:
            return None

        return sha256_array([
            evaluate_artifact,
            inputs["schemaDigest"],
        ])

    if node == "publish":

        register_artifact = current_parent_artifact(session, node)

        if register_artifact is None:
            return None

        return sha256_array([
            register_artifact,
            inputs["publishConfig"],
        ])

    return None


def cache_entry(session, node):
    key = calculate_key(session, node)

    if key is None:
        return None

    return session["cache"][node].get(key)


def dependency_digests(session, node, key):
    """
    Response dependencyDigests contains the named inputs plus
    cacheKey.

    Parent artifact dependencies are represented exactly where
    the DAG key definition requires them.
    """

    inputs = session["inputs"]
    result = {}

    if node == "verify_data":
        result["generation"] = inputs["generation"]
        result["checksum"] = inputs["checksum"]

    elif node == "prepare":
        result["canonicalData"] = inputs["canonicalData"]
        result["prepareCode"] = inputs["prepareCode"]
        result["prepareConfig"] = inputs["prepareConfig"]

    elif node == "train":
        result["prepareArtifact"] = current_parent_artifact(
            session, node
        )
        result["trainCode"] = inputs["trainCode"]
        result["trainConfig"] = inputs["trainConfig"]
        result["runtime"] = inputs["runtime"]

    elif node == "evaluate":
        result["trainArtifact"] = current_parent_artifact(
            session, node
        )
        result["canonicalData"] = inputs["canonicalData"]
        result["evaluateCode"] = inputs["evaluateCode"]
        result["evaluateConfig"] = inputs["evaluateConfig"]

    elif node == "register":
        result["evaluateArtifact"] = current_parent_artifact(
            session, node
        )
        result["schemaDigest"] = inputs["schemaDigest"]

    elif node == "publish":
        result["registerArtifact"] = current_parent_artifact(
            session, node
        )
        result["publishConfig"] = inputs["publishConfig"]

    result["cacheKey"] = key

    return result


# =========================================================
# Validation
# =========================================================

def valid_request(body):
    if not isinstance(body, dict):
        return False

    if not nonempty_string(body.get("session")):
        return False

    if not safe_int(body.get("revision")):
        return False

    inputs = body.get("inputs")

    if not isinstance(inputs, dict):
        return False

    # All required inputs must be non-empty strings.
    for name in REQUIRED_INPUTS:
        if not nonempty_string(inputs.get(name)):
            return False

    if not isinstance(body.get("events"), list):
        return False

    return True


def valid_event(event):
    if not isinstance(event, dict):
        return False

    expected = {
        "eventId",
        "revision",
        "node",
        "attempt",
        "status",
        "key",
        "artifactDigest",
        "receiptId",
    }

    # Exactly eight fields.
    if set(event.keys()) != expected:
        return False

    if not nonempty_string(event["eventId"]):
        return False

    if not safe_int(event["revision"]):
        return False

    if event["node"] not in DAG:
        return False

    if not safe_int(event["attempt"]):
        return False

    if event["status"] not in {
        "started",
        "succeeded",
        "retryable_failed",
        "terminal_failed",
    }:
        return False

    if not nonempty_string(event["key"]):
        return False

    # Success => artifact required.
    if event["status"] == "succeeded":
        if not nonempty_string(event["artifactDigest"]):
            return False
    else:
        # All non-success events require null artifact.
        if event["artifactDigest"] is not None:
            return False

    # Exact receipt rule.
    if (
        event["status"] == "succeeded"
        and event["node"] in {"register", "publish"}
    ):
        expected_receipt = (
            f"receipt:{event['node']}:{event['key']}"
        )

        if event["receiptId"] != expected_receipt:
            return False

    else:
        if event["receiptId"] is not None:
            return False

    return True


def event_json(event):
    return compact_json(event)


# =========================================================
# Event processing
# =========================================================

def process_event(session, event):
    event_id = event["eventId"]
    encoded = event_json(event)

    # -----------------------------------------------------
    # Event ID replay
    # -----------------------------------------------------

    if event_id in session["eventIds"]:

        if session["eventIds"][event_id] == encoded:
            return "ignored"

        raise ValueError("EVENT_ID_CONFLICT")

    # -----------------------------------------------------
    # Wrong revision => ignore.
    # -----------------------------------------------------

    if event["revision"] != session["revision"]:
        return "ignored"

    # -----------------------------------------------------
    # Invalid event => ignore.
    # -----------------------------------------------------

    if not valid_event(event):
        return "ignored"

    node = event["node"]

    # -----------------------------------------------------
    # Parent/key gating.
    # -----------------------------------------------------

    key = calculate_key(session, node)

    if key is None:
        return "ignored"

    if event["key"] != key:
        return "ignored"

    # -----------------------------------------------------
    # Current state.
    # -----------------------------------------------------

    current = session["nodes"][node]

    status = current["status"]
    current_attempt = current["attempt"]

    incoming_status = event["status"]
    incoming_attempt = event["attempt"]

    # -----------------------------------------------------
    # Immutable successful evidence.
    # -----------------------------------------------------

    evidence = session["evidence"][node].get(key)

    if evidence is not None:

        if (
            incoming_status == "succeeded"
            and event["artifactDigest"]
            != evidence["artifactDigest"]
        ):
            raise ValueError("EVIDENCE_CONFLICT")

        # Same artifact is still a new event, so it cannot
        # mutate an already successful key.
        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # No previous state.
    # -----------------------------------------------------

    if status is None:

        if (
            incoming_status == "started"
            and incoming_attempt == 1
        ):
            current["status"] = "started"
            current["attempt"] = 1
            current["key"] = key
            current["startEventId"] = event_id

            session["eventIds"][event_id] = encoded

            return "accepted"

        # Completion / attempt > 1 without first start.
        session["eventIds"][event_id] = encoded
        return "ignored"

    # -----------------------------------------------------
    # started(n)
    # -----------------------------------------------------

    if status == "started":

        if incoming_attempt < current_attempt:
            session["eventIds"][event_id] = encoded
            return "ignored"

        if (
            incoming_attempt == current_attempt
            and incoming_status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
        ):

            if incoming_status == "succeeded":

                artifact = event["artifactDigest"]

                current["status"] = "succeeded"
                current["artifactDigest"] = artifact
                current["successEventId"] = event_id
                current["key"] = key

                session["artifacts"][node] = artifact

                # Immutable first successful evidence.
                session["evidence"][node][key] = {
                    "artifactDigest": artifact,
                    "eventId": event_id,
                }

                # Content-addressed cache.
                session["cache"][node][key] = {
                    "artifactDigest": artifact,
                    "eventId": event_id,
                }

            elif incoming_status == "retryable_failed":

                current["status"] = "retryable_failed"
                current["key"] = key

            else:

                current["status"] = "terminal_failed"
                current["key"] = key

            session["eventIds"][event_id] = encoded

            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # retryable_failed(n)
    # -----------------------------------------------------

    if status == "retryable_failed":

        if incoming_attempt < current_attempt:
            session["eventIds"][event_id] = encoded
            return "ignored"

        if (
            incoming_status == "started"
            and incoming_attempt == current_attempt + 1
        ):
            current["status"] = "started"
            current["attempt"] = incoming_attempt
            current["key"] = key
            current["startEventId"] = event_id

            session["eventIds"][event_id] = encoded

            return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # terminal_failed
    # -----------------------------------------------------

    if status == "terminal_failed":
        raise ValueError("STATUS_CONFLICT")

    # -----------------------------------------------------
    # succeeded
    # -----------------------------------------------------

    if status == "succeeded":
        raise ValueError("STATUS_CONFLICT")

    raise ValueError("STATUS_CONFLICT")


# =========================================================
# Response
# =========================================================

def response_nodes(session):
    output = []

    for node in DAG:

        current = session["nodes"][node]
        parent = PARENT[node]

        # -------------------------------------------------
        # Parent gating.
        # -------------------------------------------------

        if parent is not None:

            parent_key = calculate_key(session, parent)
            parent_cache = (
                session["cache"][parent].get(parent_key)
                if parent_key is not None
                else None
            )

            parent_artifact = (
                session["artifacts"].get(parent)
            )

            parent_status = session["nodes"][parent]["status"]

            # Parent terminal in current execution.
            if parent_status == "terminal_failed":

                output.append({
                    "node": node,
                    "action": "block",
                    "reasonCodes": [
                        "UPSTREAM_TERMINAL"
                    ],
                    "dependencyDigests": {},
                    "triggeringEventIds": [],
                })
                continue

            # Parent may be reusable through cache.
            if (
                parent_artifact is None
                and parent_cache is None
            ):
                triggering = []

                parent_start = session["nodes"][parent][
                    "startEventId"
                ]

                if parent_start is not None:
                    triggering.append(parent_start)

                output.append({
                    "node": node,
                    "action": "block",
                    "reasonCodes": [
                        "UPSTREAM_PENDING"
                    ],
                    "dependencyDigests": {},
                    "triggeringEventIds": triggering,
                })
                continue

        # -------------------------------------------------
        # Current key.
        # -------------------------------------------------

        key = calculate_key(session, node)

        if key is None:

            output.append({
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "UPSTREAM_PENDING"
                ],
                "dependencyDigests": {},
                "triggeringEventIds": [],
            })
            continue

        # -------------------------------------------------
        # Cache hit.
        # -------------------------------------------------

        cached = session["cache"][node].get(key)

        if cached is not None:

            output.append({
                "node": node,
                "action": "reuse",
                "reasonCodes": [
                    "CACHE_HIT"
                ],
                "dependencyDigests": dependency_digests(
                    session,
                    node,
                    key,
                ),
                "triggeringEventIds": [
                    cached["eventId"]
                ],
            })
            continue

        # -------------------------------------------------
        # Running.
        # -------------------------------------------------

        if (
            current["status"] == "started"
            and current["key"] == key
        ):

            output.append({
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "RUNNING"
                ],
                "dependencyDigests": dependency_digests(
                    session,
                    node,
                    key,
                ),
                "triggeringEventIds": [
                    current["startEventId"]
                ],
            })
            continue

        # -------------------------------------------------
        # Terminal.
        # -------------------------------------------------

        if (
            current["status"] == "terminal_failed"
            and current["key"] == key
        ):

            output.append({
                "node": node,
                "action": "block",
                "reasonCodes": [
                    "TERMINAL_FAILURE"
                ],
                "dependencyDigests": dependency_digests(
                    session,
                    node,
                    key,
                ),
                "triggeringEventIds": [],
            })
            continue

        # -------------------------------------------------
        # Retryable failure.
        # -------------------------------------------------

        if (
            current["status"] == "retryable_failed"
            and current["key"] == key
        ):

            output.append({
                "node": node,
                "action": "rerun",
                "reasonCodes": [
                    "RETRYABLE_FAILURE"
                ],
                "dependencyDigests": dependency_digests(
                    session,
                    node,
                    key,
                ),
                "triggeringEventIds": [],
            })
            continue

        # -------------------------------------------------
        # Ready with cache miss.
        # -------------------------------------------------

        output.append({
            "node": node,
            "action": "rerun",
            "reasonCodes": [
                "CACHE_MISS"
            ],
            "dependencyDigests": dependency_digests(
                session,
                node,
                key,
            ),
            "triggeringEventIds": [],
        })

    return output


# =========================================================
# POST /pipeline
# =========================================================

@app.route("/pipeline", methods=["POST"])
def pipeline():

    # -----------------------------------------------------
    # Request validation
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

    if not valid_request(body):
        return jsonify({
            "error": "INVALID_REQUEST"
        }), 409

    session_id = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    with LOCK:

        # =================================================
        # NEW SESSION
        # =================================================

        if session_id not in SESSIONS:

            SESSIONS[session_id] = new_session(
                revision,
                inputs,
            )

        else:

            old = SESSIONS[session_id]

            # ---------------------------------------------
            # Older revision.
            # ---------------------------------------------

            if revision < old["revision"]:

                ignored = []

                for event in events:
                    if (
                        isinstance(event, dict)
                        and nonempty_string(
                            event.get("eventId")
                        )
                    ):
                        ignored.append(event["eventId"])

                return jsonify({
                    "revision": old["revision"],
                    "acceptedEventIds": [],
                    "ignoredEventIds": ignored,
                    "nodes": response_nodes(old),
                })

            # ---------------------------------------------
            # Same revision.
            # ---------------------------------------------

            if revision == old["revision"]:

                if (
                    old["inputFingerprint"]
                    != canonical_inputs(inputs)
                ):
                    return jsonify({
                        "error": "REVISION_CONFLICT"
                    }), 409

            # ---------------------------------------------
            # New revision.
            # ---------------------------------------------

            elif revision > old["revision"]:

                replacement = new_session(
                    revision,
                    inputs,
                )

                # CRITICAL:
                # successful cache survives revisions.
                replacement["cache"] = json.loads(
                    json.dumps(old["cache"])
                )

                # Immutable successful evidence also survives.
                replacement["evidence"] = json.loads(
                    json.dumps(old["evidence"])
                )

                # Current attempts, terminal states,
                # current artifacts and event IDs are cleared.
                SESSIONS[session_id] = replacement

        session = SESSIONS[session_id]

        # =================================================
        # Atomic event batch
        # =================================================

        before = json.loads(json.dumps(session))

        accepted = []
        ignored = []

        try:

            for event in events:

                # Invalid events do not consume IDs.
                if not valid_event(event):

                    if (
                        isinstance(event, dict)
                        and nonempty_string(
                            event.get("eventId")
                        )
                    ):
                        ignored.append(event["eventId"])

                    continue

                result = process_event(
                    session,
                    event,
                )

                if result == "accepted":
                    accepted.append(event["eventId"])
                else:
                    ignored.append(event["eventId"])

        except ValueError as exc:

            # Whole batch rollback.
            SESSIONS[session_id] = before

            return jsonify({
                "error": str(exc)
            }), 409

        # =================================================
        # Response
        # =================================================

        return jsonify({
            "revision": session["revision"],
            "acceptedEventIds": accepted,
            "ignoredEventIds": ignored,
            "nodes": response_nodes(session),
        })


# =========================================================
# Local health check
# =========================================================

@app.route("/", methods=["GET"])
def index():
    return "pipeline controller running", 200


if __name__ == "__main__":
    import os

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        threaded=True,
    )
