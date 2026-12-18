"""Minimal Firestore + Firebase Auth REST client.

Only what the worker needs: anonymous sign-up, token refresh, get/list/runQuery,
transactions (beginTransaction/commit) and field transforms (REQUEST_TIME, increment).
Every call to Google's servers sends the Referer header the project's API key is
restricted to. Against the local emulator no Referer or real token is needed.
"""
from __future__ import annotations

import datetime as _dt
import secrets
import string
import time
from dataclasses import dataclass
from typing import Any

import requests

LIVE_REFERER = "https://lovely-pie-745ca3.netlify.app/"
DEFAULT_API_KEY = "AIzaSyB-2l_fX1iWxIekv2C9nyXvjyjJkL7hGQY"  # public web key (referrer-restricted)
DEFAULT_PROJECT = "tc300-lab"
APP_ID = "tc300-lab"
DATA_PATH = f"artifacts/{APP_ID}/public/data"


class FirestoreError(RuntimeError):
    def __init__(self, status: int, message: str, body: Any = None):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.body = body

    @property
    def permission_denied(self) -> bool:
        return self.status == 403

    @property
    def aborted(self) -> bool:  # transaction contention
        return self.status == 409


class ServerTime:
    """Marker: set this field to the server's request time (REQUEST_TIME transform)."""


class Increment:
    def __init__(self, n: int):
        self.n = int(n)


SERVER_TIME = ServerTime()


def random_id(n: int = 20) -> str:
    alphabet = string.ascii_letters + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(n))


# ---------------------------------------------------------------- value encoding
def encode(v: Any) -> dict:
    if v is None:
        return {"nullValue": None}
    if isinstance(v, bool):
        return {"booleanValue": v}
    if isinstance(v, int):
        return {"integerValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, str):
        return {"stringValue": v}
    if isinstance(v, _dt.datetime):
        return {"timestampValue": v.astimezone(_dt.timezone.utc).isoformat().replace("+00:00", "Z")}
    if isinstance(v, dict):
        return {"mapValue": {"fields": {k: encode(x) for k, x in v.items()}}}
    if isinstance(v, (list, tuple)):
        return {"arrayValue": {"values": [encode(x) for x in v]}}
    raise TypeError(f"cannot encode {type(v)}")


def decode(v: dict) -> Any:
    if "nullValue" in v:
        return None
    if "booleanValue" in v:
        return v["booleanValue"]
    if "integerValue" in v:
        return int(v["integerValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "stringValue" in v:
        return v["stringValue"]
    if "timestampValue" in v:
        s = v["timestampValue"].replace("Z", "+00:00")
        if "." in s:  # trim nanoseconds to microseconds for fromisoformat
            head, rest = s.split(".", 1)
            frac, tz = rest[:-6], rest[-6:]
            s = f"{head}.{frac[:6].ljust(6, '0')}{tz}"
        return _dt.datetime.fromisoformat(s)
    if "mapValue" in v:
        return {k: decode(x) for k, x in v["mapValue"].get("fields", {}).items()}
    if "arrayValue" in v:
        return [decode(x) for x in v["arrayValue"].get("values", [])]
    if "referenceValue" in v:
        return v["referenceValue"]
    return None


def split_fields(data: dict, prefix: str = "") -> tuple[dict, list[dict]]:
    """Separate plain values from transform markers (also inside nested maps)."""
    plain: dict = {}
    transforms: list[dict] = []
    for k, v in data.items():
        path = f"{prefix}{k}"
        if isinstance(v, ServerTime):
            transforms.append({"fieldPath": path, "setToServerValue": "REQUEST_TIME"})
        elif isinstance(v, Increment):
            transforms.append({"fieldPath": path, "increment": {"integerValue": str(v.n)}})
        elif isinstance(v, dict):
            sub_plain, sub_tr = split_fields(v, path + ".")
            plain[k] = sub_plain
            transforms.extend(sub_tr)
        else:
            plain[k] = v
    return plain, transforms


@dataclass
class Endpoints:
    firestore: str      # .../v1
    identity: str       # .../v1 (identitytoolkit)
    securetoken: str    # .../v1/token
    referer: str | None

    @classmethod
    def live(cls) -> "Endpoints":
        return cls("https://firestore.googleapis.com/v1",
                   "https://identitytoolkit.googleapis.com/v1",
                   "https://securetoken.googleapis.com/v1/token",
                   LIVE_REFERER)

    @classmethod
    def emulator(cls, firestore_host: str, auth_host: str) -> "Endpoints":
        return cls(f"http://{firestore_host}/v1",
                   f"http://{auth_host}/identitytoolkit.googleapis.com/v1",
                   f"http://{auth_host}/securetoken.googleapis.com/v1/token",
                   None)


class Session:
    """Anonymous Firebase identity with automatic token refresh."""

    def __init__(self, ep: Endpoints, api_key: str, uid: str | None = None,
                 refresh_token: str | None = None, read_only: bool = False):
        self.ep = ep
        self.read_only = read_only
        self.api_key = api_key
        self.uid = uid
        self.refresh_token = refresh_token
        self.id_token: str | None = None
        self.expires_at = 0.0
        self.http = requests.Session()
        if ep.referer:
            self.http.headers["Referer"] = ep.referer
        self.http.headers["User-Agent"] = "tc300-worker"

    def sign_up_anonymous(self) -> None:
        r = self.http.post(f"{self.ep.identity}/accounts:signUp",
                           params={"key": self.api_key}, json={"returnSecureToken": True}, timeout=30)
        body = _json(r)
        if r.status_code != 200:
            raise FirestoreError(r.status_code, _msg(body), body)
        self.uid = body["localId"]
        self.refresh_token = body["refreshToken"]
        self.id_token = body["idToken"]
        self.expires_at = time.time() + int(body.get("expiresIn", 3600)) - 120

    def refresh(self) -> None:
        if not self.refresh_token:
            raise RuntimeError("no refresh token: sign up first")
        r = self.http.post(self.ep.securetoken, params={"key": self.api_key},
                           data={"grant_type": "refresh_token", "refresh_token": self.refresh_token},
                           timeout=30)
        body = _json(r)
        if r.status_code != 200:
            raise FirestoreError(r.status_code, _msg(body), body)
        self.id_token = body["id_token"]
        self.refresh_token = body["refresh_token"]
        self.uid = body["user_id"]
        self.expires_at = time.time() + int(body.get("expires_in", 3600)) - 120

    def token(self) -> str:
        if not self.id_token or time.time() > self.expires_at:
            if self.refresh_token:
                self.refresh()
            else:
                self.sign_up_anonymous()
        return self.id_token  # type: ignore[return-value]


class Firestore:
    def __init__(self, session: Session, project: str = DEFAULT_PROJECT):
        self.s = session
        self.project = project
        self.root = f"projects/{project}/databases/(default)/documents"

    # ------------------------------------------------------------ plumbing
    def _req(self, method: str, url: str, **kw) -> Any:
        for attempt in range(4):
            # read_only sessions never sign in: public reads need no identity (rules: allow read: if true).
            headers = {} if self.s.read_only else {"Authorization": f"Bearer {self.s.token()}"}
            r = self.s.http.request(method, url, headers=headers, timeout=60, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            body = _json(r)
            if r.status_code >= 300:
                raise FirestoreError(r.status_code, _msg(body), body)
            return body
        raise FirestoreError(599, "retries exhausted")

    def name(self, collection: str, doc_id: str) -> str:
        return f"{self.root}/{DATA_PATH}/{collection}/{doc_id}"

    # ------------------------------------------------------------ reads
    def get(self, collection: str, doc_id: str, transaction: str | None = None) -> dict | None:
        if transaction:
            # Reads inside a transaction use batchGet (a plain GET with ?transaction= hangs on the emulator).
            body = self._req("POST", f"{self.s.ep.firestore}/{self.root}:batchGet",
                             json={"documents": [self.name(collection, doc_id)], "transaction": transaction})
            found = next((x["found"] for x in body if "found" in x), None)
            return _doc(found) if found else None
        try:
            body = self._req("GET", f"{self.s.ep.firestore}/{self.name(collection, doc_id)}")
        except FirestoreError as e:
            if e.status == 404:
                return None
            raise
        return _doc(body)

    def list(self, collection: str, page_size: int = 100, max_docs: int = 500) -> list[dict]:
        out: list[dict] = []
        token = None
        while len(out) < max_docs:
            params: dict = {"pageSize": page_size}
            if token:
                params["pageToken"] = token
            body = self._req("GET", f"{self.s.ep.firestore}/{self.root}/{DATA_PATH}/{collection}", params=params)
            out.extend(_doc(d) for d in body.get("documents", []))
            token = body.get("nextPageToken")
            if not token:
                break
        return out[:max_docs]

    def run_query(self, collection: str, where: list[tuple[str, str, Any]] | None = None,
                  order_by: tuple[str, str] | None = None, limit: int = 50, from_id: str | None = None) -> list[dict]:
        sq: dict = {"from": [{"collectionId": collection}], "limit": limit}
        filters = []
        for field, op, value in where or []:
            filters.append({"fieldFilter": {"field": {"fieldPath": field}, "op": op, "value": encode(value)}})
        if len(filters) == 1:
            sq["where"] = filters[0]
        elif filters:
            sq["where"] = {"compositeFilter": {"op": "AND", "filters": filters}}
        if order_by:
            sq["orderBy"] = [{"field": {"fieldPath": order_by[0]}, "direction": order_by[1]}]
        if from_id:      # by document id, starting at from_id
            sq["orderBy"] = [{"field": {"fieldPath": "__name__"}, "direction": "ASCENDING"}]
            sq["startAt"] = {"before": True, "values": [{"referenceValue": self.name(collection, from_id)}]}
        parent = f"{self.s.ep.firestore}/{self.root}/{DATA_PATH}"
        body = self._req("POST", f"{parent}:runQuery", json={"structuredQuery": sq})
        return [_doc(x["document"]) for x in body if "document" in x]

    def find(self, collection: str, statuses: list[str], accept, start: str, page: int = 20, max_pages: int = 10) -> list[dict]:
        """Documents with one of these statuses that accept() likes, looking from the id `start` and then round from the
        beginning, page by page, until a page has some. With a random `start` a crowd of volunteers spreads over the
        whole queue, and entries nobody can use cannot hide the rest of it."""
        op = ("status", "IN", list(statuses)) if len(statuses) > 1 else ("status", "EQUAL", statuses[0])
        at, wrapped = start, False
        for _ in range(max_pages):
            docs = self.run_query(collection, [op], limit=page, from_id=at)
            full = len(docs) == page
            last = docs[-1]["id"] if docs else ""
            good = [d for d in docs if not (wrapped and d["id"] >= start) and accept(d)]
            if good and (full or wrapped):
                return good
            if full and not (wrapped and last >= start):
                at = last + "-"           # the next possible id
                continue
            if wrapped:
                return good
            # end of the list: go on from the beginning, keeping what we have (a short queue is seen whole)
            wrapped, at = True, "-"
            if good:
                seen = {d["id"] for d in good}
                more = self.run_query(collection, [op], limit=page, from_id=at)
                return good + [d for d in more if d["id"] not in seen and d["id"] < start and accept(d)]
        return []

    # ------------------------------------------------------------ writes
    def begin_transaction(self) -> str:
        body = self._req("POST", f"{self.s.ep.firestore}/{self.root}:beginTransaction",
                         json={"options": {"readWrite": {}}})
        return body["transaction"]

    def rollback(self, transaction: str) -> None:
        try:
            self._req("POST", f"{self.s.ep.firestore}/{self.root}:rollback", json={"transaction": transaction})
        except FirestoreError:
            pass

    def write_update(self, collection: str, doc_id: str, data: dict, *, mask: bool = True,
                     exists: bool | None = None) -> dict:
        """Build one Write. mask=True: only touch the given top-level fields (like updateDoc/merge)."""
        plain, transforms = split_fields(data)
        w: dict = {"update": {"name": self.name(collection, doc_id),
                              "fields": {k: encode(v) for k, v in plain.items()}}}
        if mask:
            w["updateMask"] = {"fieldPaths": [_quote(k) for k in plain.keys()]}
        if transforms:
            w["updateTransforms"] = [{**t, "fieldPath": _quote_path(t["fieldPath"])} for t in transforms]
        if exists is not None:
            w["currentDocument"] = {"exists": exists}
        return w

    def commit(self, writes: list[dict], transaction: str | None = None) -> dict:
        payload: dict = {"writes": writes}
        if transaction:
            payload["transaction"] = transaction
        return self._req("POST", f"{self.s.ep.firestore}/{self.root}:commit", json=payload)

    def update(self, collection: str, doc_id: str, data: dict) -> dict:
        return self.commit([self.write_update(collection, doc_id, data, exists=True)])

    def create(self, collection: str, doc_id: str, data: dict, pace: str | None = None) -> dict:
        """pace: 'c', 'f' or 'j' = kind of entry in the rules' throttle (candidates, feed, DFT jobs)."""
        writes = [self.write_update(collection, doc_id, data, mask=False, exists=False)]
        if pace:
            writes.insert(0, self.write_update("throttle", f"{self.s.uid}_{pace}", {"at": SERVER_TIME, "ref": doc_id}, mask=False))
        return self.commit(writes)

    def merge(self, collection: str, doc_id: str, data: dict) -> dict:
        return self.commit([self.write_update(collection, doc_id, data, mask=True)])


# ---------------------------------------------------------------- helpers
def _quote(seg: str) -> str:
    import re
    return seg if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", seg) else "`" + seg.replace("`", "\\`") + "`"


def _quote_path(path: str) -> str:
    return ".".join(_quote(p) for p in path.split("."))


def _doc(body: dict) -> dict:
    d = {k: decode(v) for k, v in body.get("fields", {}).items()}
    d["id"] = body["name"].rsplit("/", 1)[-1]
    d["_updateTime"] = body.get("updateTime")
    return d


def _json(r: requests.Response) -> Any:
    try:
        return r.json()
    except ValueError:
        return {"error": {"message": r.text[:300]}}


def _msg(body: Any) -> str:
    if isinstance(body, list) and body:
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err.get("status") or err)
        if err:
            return str(err)
    return str(body)[:300]
