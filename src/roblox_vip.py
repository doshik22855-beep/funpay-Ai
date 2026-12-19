"""Roblox VIP server rental automation: API client, username parser, timers, and review bonus."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Any

import aiohttp

from src.memory_store import VipOfferRule

if TYPE_CHECKING:
    from src.config import Settings
    from src.memory_store import MemoryStore, VipRentalRecord, VipServerRecord

logger = logging.getLogger(__name__)

_MSK = dt.timezone(dt.timedelta(hours=3))
MAX_PLAYERS_PER_RENTAL = 4  # Renter + up to 3 friends

# Verified rootPlaceIds for all 25 VIP catalog games (used when my-private-servers API returns empty)
KNOWN_VIP_PLACE_IDS: dict[str, int] = {
    "Fisch": 16732694052,
    "King Legacy": 4520749081,
    "Bee Swarm Simulator": 1537690962,
    "Pet Simulator 99": 8737899170,
    "Blox Fruits": 2753915549,
    "YBA": 2809202155,
    "War Tycoon": 4639625707,
    "The Forge": 76558904092080,
    "Jailbreak": 606849621,
    "Steal a Brainrot": 109983668079237,
    "Escape Tsunami for Brainrots": 131623223084840,
    "Creatures of Sonaria": 5233782396,
    "Garden Tower Defense": 108533757090220,
    "Da Hood": 2788229376,
    "Blue Lock Rivals": 18668065416,
    "Untitled Boxing Game": 13621938427,
    "Tower Defense Simulator": 3260590327,
    "Evade": 9872472334,
    "Murder Mystery 2": 142823291,
    "Brookhaven": 4924922222,
    "Dress to Impress": 15101393044,
    "Arsenal": 286090429,
    "BedWars": 6872265039,
    "Build a Boat for Treasure": 537413528,
    "Driving Empire": 3351674303,
}

_FRIEND_ADD_RE = re.compile(
    r"(?:@|\b(?:друг\w*|кент\w*|брат\w*|добав\w*|закин\w*|ник\w*|пригл\w*|тимейт\w*|сквад\w*|username|nick)\b)",
    re.IGNORECASE,
)

_LINK_FRIEND_FALLBACK_RE = re.compile(
    r"(?:добав\w*\s*(?:в\s+)?др\w*|в\s+друз\w*|прим\w*\s*заяв\w*|<13|возраст|не\s+пуска\w*|не\s+открыва\w*|ссылка\s+не\s+работа\w*)",
    re.IGNORECASE,
)

_REFUND_REQ_RE = re.compile(
    r"(?:возврат\w*|маниб[еэ]к\w*|верни(?:те)?(?:\s+\S+){0,3}\s+(?:деньг\w*|оплат\w*|средств\w*|бабк\w*)|"
    r"отмен(?:и|ить|ите|а)(?:\s+\S+){0,3}\s*(?:заказ\w*|аренд\w*|очеред\w*|покупк\w*)|"
    r"не\s+хочу\s+ждать|ждать\s+не\s+буду|не\s+буду\s+(?:столько\s+)?ждать|мне\s+не\s+надо|refund)",
    re.IGNORECASE,
)

_REFUND_NEGATED_RE = re.compile(
    r"(?:возврат\w*\s+(?:невозмож|не\s+подлеж|нет|не\s+дела)|без\s+возврат|а\s+возврат\s+есть\?)",
    re.IGNORECASE,
)


_REFUND_FUZZY_TARGETS = ("возврат", "манибек", "манибэк", "refund")


def is_refund_request_text(text: str) -> bool:
    """Detect explicit or typoed buyer requests to cancel / refund an order."""
    if not text:
        return False
    if _REFUND_NEGATED_RE.search(text) and "верни" not in text.lower() and "отмен" not in text.lower():
        return False
    if _REFUND_REQ_RE.search(text):
        return True
    tokens = re.findall(r"[a-zа-яё]{5,14}", text.lower())
    if len(tokens) <= 5:
        for tok in tokens:
            for target in _REFUND_FUZZY_TARGETS:
                if tok[0] == target[0] and SequenceMatcher(None, tok, target).ratio() >= 0.80:
                    return True
    return False

_STOP_WORDS = {
    "roblox",
    "funpay",
    "blox",
    "fruits",
    "fruit",
    "fisch",
    "swarm",
    "simulator",
    "doors",
    "adopt",
    "vip",
    "server",
    "link",
    "http",
    "https",
    "www",
    "com",
    "share",
    "code",
    "privet",
    "spasibo",
    "nick",
    "username",
    "name",
    "friend",
    "friends",
    "please",
    "pls",
    "plz",
    "help",
    "ban",
    "admin",
}

_PREFIX_USER_RE = re.compile(
    r"(?:@|(?:ник|логин|акк|аккаунт|username|nick|user)\s*[:=\-–—]?\s*)([A-Za-z0-9_]{3,20})",
    re.IGNORECASE,
)
_WORD_USER_RE = re.compile(r"\b([A-Za-z0-9_]{3,20})\b")


@dataclass(frozen=True)
class RobloxUser:
    """Resolved public Roblox account."""

    user_id: int
    username: str
    display_name: str


@dataclass(frozen=True)
class RobloxServerInfo:
    """Discovered Roblox VIP server owned by the twin account."""

    vip_server_id: int
    name: str
    game_name: str
    universe_id: int | None
    invite_link: str


@dataclass(frozen=True)
class RobloxActionResult:
    """Outcome of a Roblox friend / whitelist / VIP link operation."""

    ok: bool
    action: str
    detail: str = ""
    needs_manual: bool = False
    captcha_required: bool = False
    new_invite_link: str = ""


def format_duration_human(hours: float) -> str:
    """Render rental duration concisely in Russian."""
    if hours >= 24 and abs(hours % 24) < 0.05:
        days = int(round(hours / 24))
        return f"{days} дн."
    if hours >= 1:
        if abs(hours - round(hours)) < 0.05:
            return f"{int(round(hours))} ч."
        return f"{hours:.1f} ч."
    mins = max(1, int(round(hours * 60)))
    return f"{mins} мин."


def format_expiry_msk(expires_at: float | None) -> str:
    """Format UNIX timestamp as DD.MM HH:MM МСК."""
    if expires_at is None:
        return "после выдачи"
    t = dt.datetime.fromtimestamp(expires_at, tz=_MSK)
    return t.strftime("%d.%m %H:%M МСК")


def format_remaining_human(expires_at: float | None, now: float | None = None) -> str:
    """Format remaining rental time in compact Russian form."""
    if expires_at is None:
        return "ждёт старт"
    ref = now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp()
    rem = int(expires_at - ref)
    if rem <= 0:
        return "истекло"
    days, rem = divmod(rem, 86400)
    hours, rem = divmod(rem, 3600)
    mins = rem // 60
    if days > 0:
        return f"{days}д {hours}ч"
    if hours > 0:
        return f"{hours}ч {mins}м"
    return f"{max(1, mins)}м"


def _compute_queue_eta(
    store: MemoryStore,
    server_id: int,
    busy: VipRentalRecord,
    *,
    before_rental_id: int | None = None,
    now: float | None = None,
) -> tuple[float, int]:
    """Return `(estimated_free_ts, ahead_queued_count)` summing `busy` + queued orders ahead."""
    cur = dt.datetime.now(dt.timezone.utc).timestamp() if now is None else now
    if busy.status == "active" and busy.expires_at is not None:
        free_ts = max(cur, float(busy.expires_at))
    else:
        free_ts = cur + float(busy.duration_hours) * 3600.0

    ahead = 0
    for q in store.list_queued_rentals_for_server(server_id):
        if before_rental_id is not None and q.id >= before_rental_id:
            break
        if q.id == busy.id:
            continue
        free_ts += float(q.duration_hours) * 3600.0
        ahead += 1
    return free_ts, ahead


def _format_busy_eta_phrase(
    store: MemoryStore,
    server_id: int,
    busy: VipRentalRecord,
    *,
    before_rental_id: int | None = None,
    now: float | None = None,
) -> tuple[str, int]:
    free_ts, ahead = _compute_queue_eta(
        store,
        server_id,
        busy,
        before_rental_id=before_rental_id,
        now=now,
    )
    until_msk = format_expiry_msk(free_ts)
    rem_str = format_remaining_human(free_ts, now=now)
    if ahead > 0:
        return f"до ~{until_msk} (осталось {rem_str} · в очереди перед вами: {ahead} чел.)", ahead
    if busy.status == "active" and busy.expires_at is not None:
        return f"до {until_msk} (осталось {rem_str})", 0
    return f"до ~{until_msk} (оформляется аренда на {format_duration_human(busy.duration_hours)})", 0


def _looks_like_friend_add_message(text: str) -> bool:
    """Detect when an active renter is trying to invite friend(s) by Roblox nick."""
    clean = (text or "").strip()
    if not clean:
        return False
    cands = extract_roblox_username_candidates(clean)
    if not cands:
        return False
    if _FRIEND_ADD_RE.search(clean):
        return True
    # Bare 1-4 Roblox usernames with no Cyrillic prose
    if not re.search(r"[а-яё]", clean, re.IGNORECASE) and len(clean.split()) <= 5:
        return True
    return False


def format_vip_occupancy_summary(store: MemoryStore, *, now: float | None = None) -> str:
    """Build live VIP occupancy status string for AI prompts so buyers get accurate availability times."""
    cur = dt.datetime.now(dt.timezone.utc).timestamp() if now is None else now
    servers = {s.id: s for s in store.list_vip_servers()}
    if not servers:
        return ""
    rentals = store.list_vip_rentals(
        statuses=("active", "waiting_nick", "pending_manual", "queued"),
        limit=200,
    )
    busy_by_srv: dict[int, VipRentalRecord] = {}
    queued_by_srv: dict[int, int] = {}
    for r in rentals:
        if r.status == "queued":
            queued_by_srv[r.server_id] = queued_by_srv.get(r.server_id, 0) + 1
            continue
        prev = busy_by_srv.get(r.server_id)
        if prev is None or (r.status == "active" and prev.status != "active") or (
            r.expires_at and prev.expires_at and r.expires_at > prev.expires_at
        ):
            busy_by_srv[r.server_id] = r

    if not busy_by_srv:
        return (
            "Все VIP-серверы сейчас СВОБОДНЫ — покупатель может заходить сразу после оплаты "
            "(1 игра = 1 личный арендатор)."
        )

    lines: list[str] = []
    for srv_id, r in busy_by_srv.items():
        srv = servers.get(srv_id)
        name = srv.name if srv else f"#{srv_id}"
        free_ts, q_cnt = _compute_queue_eta(store, srv_id, r, before_rental_id=None, now=cur)
        until_msk = format_expiry_msk(free_ts)
        rem_str = format_remaining_human(free_ts, now=cur)
        if q_cnt > 0:
            cur_note = (
                f"сейчас играет до {format_expiry_msk(r.expires_at)}"
                if r.status == "active" and r.expires_at is not None
                else f"оформляется на {format_duration_human(r.duration_hours)}"
            )
            lines.append(f"- {name}: ЗАНЯТ до {until_msk} (осталось ~{rem_str} · {cur_note} + в очереди ещё {q_cnt} чел.)")
        else:
            lines.append(f"- {name}: ЗАНЯТ до {until_msk} (осталось {rem_str})")
    lines.append("Любая другая игра из VIP-каталога, которой нет в списке выше — сейчас СВОБОДНА.")
    return "\n".join(lines)


def _is_plausible_roblox_username(token: str) -> bool:
    """Validate basic Roblox username syntax (3-20 chars, <=1 underscore, has ASCII letter)."""
    if not (3 <= len(token) <= 20):
        return False
    if token.lower() in _STOP_WORDS:
        return False
    if token.startswith("_") or token.endswith("_"):
        return False
    if token.count("_") > 1:
        return False
    if not any("a" <= ch.lower() <= "z" for ch in token):
        return False
    return bool(re.fullmatch(r"[A-Za-z0-9_]+", token))


def extract_roblox_username_candidates(text: str) -> list[str]:
    """Extract likely Roblox usernames from buyer message text, prioritized."""
    if not text:
        return []
    # Strip URLs so share links or domains aren't misread as nicknames, and fix `@ nick` typos.
    cleaned = re.sub(r"https?://\S+", " ", text)
    cleaned = re.sub(r"@\s+", "@", cleaned)
    seen: set[str] = set()
    ordered: list[str] = []

    for match in _PREFIX_USER_RE.finditer(cleaned):
        cand = match.group(1).strip()
        if _is_plausible_roblox_username(cand) and cand.lower() not in seen:
            seen.add(cand.lower())
            ordered.append(cand)

    for match in _WORD_USER_RE.finditer(cleaned):
        cand = match.group(1).strip()
        if _is_plausible_roblox_username(cand) and cand.lower() not in seen:
            seen.add(cand.lower())
            ordered.append(cand)

    return ordered[:8]


class RobloxClient:
    """Lightweight async client for public lookup and `.ROBLOSECURITY` VIP/friend endpoints."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout = aiohttp.ClientTimeout(total=timeout_seconds)

    @staticmethod
    def _headers(cookie: str = "", csrf: str = "") -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        }
        if cookie:
            clean_cookie = cookie.strip()
            if clean_cookie.startswith(".ROBLOSECURITY="):
                headers["Cookie"] = clean_cookie
            else:
                headers["Cookie"] = f".ROBLOSECURITY={clean_cookie}"
        if csrf:
            headers["X-CSRF-Token"] = csrf
        return headers

    @staticmethod
    def _looks_like_captcha(status: int, headers: Any, body_text: str) -> bool:
        if headers.get("rblx-challenge-id") or headers.get("Rblx-Challenge-Id"):
            return True
        low = (body_text or "").lower()
        return status == 403 and ("captcha" in low or "challenge" in low or "arkose" in low)

    async def _authed_request(
        self,
        method: str,
        url: str,
        cookie: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any] | list[Any] | None, str, bool]:
        """Perform an authenticated Roblox web request with automatic X-CSRF-Token refresh."""
        clean = (cookie or "").strip()
        if not clean:
            return 401, None, "ROBLOX_COOKIE не настроен", False

        csrf = ""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            for attempt in range(2):
                async with session.request(
                    method,
                    url,
                    headers=self._headers(clean, csrf),
                    json=json_body,
                ) as resp:
                    text = await resp.text()
                    new_csrf = resp.headers.get("x-csrf-token") or resp.headers.get("X-CSRF-Token") or ""
                    if resp.status == 403 and new_csrf and attempt == 0:
                        csrf = new_csrf
                        continue
                    is_captcha = self._looks_like_captcha(resp.status, resp.headers, text)
                    data: Any = None
                    try:
                        data = await resp.json(content_type=None)
                    except Exception:
                        data = None
                    return resp.status, data, text, is_captcha
        return 500, None, "Unexpected retry termination", False

    async def resolve_usernames(self, usernames: list[str]) -> dict[str, RobloxUser]:
        """Batch-resolve exact Roblox usernames using public API (no auth required)."""
        cleaned = [u.strip() for u in usernames if u.strip()][:20]
        if not cleaned:
            return {}
        url = "https://users.roblox.com/v1/usernames/users"
        payload = {"usernames": cleaned, "excludeBannedUsers": True}
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.post(url, json=payload, headers=self._headers()) as resp:
                if resp.status != 200:
                    logger.debug("Roblox username lookup failed (%s): %s", resp.status, await resp.text())
                    return {}
                data = await resp.json(content_type=None)

        out: dict[str, RobloxUser] = {}
        for item in (data or {}).get("data", []):
            uname = str(item.get("name") or "")
            uid = item.get("id")
            if uname and isinstance(uid, int):
                out[uname.lower()] = RobloxUser(
                    user_id=uid,
                    username=uname,
                    display_name=str(item.get("displayName") or uname),
                )
        return out

    async def resolve_many_from_message(self, text: str, *, limit: int = MAX_PLAYERS_PER_RENTAL) -> list[RobloxUser]:
        """Resolve up to `limit` unique valid Roblox accounts mentioned in a message."""
        candidates = extract_roblox_username_candidates(text)
        if not candidates:
            return []

        deduped: list[str] = []
        seen_names: set[str] = set()
        for cand in candidates:
            low = cand.lower()
            if low not in seen_names:
                seen_names.add(low)
                deduped.append(cand)

        out: list[RobloxUser] = []
        seen_ids: set[int] = set()
        use_batch = (
            type(self).resolve_usernames is not RobloxClient.resolve_usernames
            or type(self).resolve_from_message is RobloxClient.resolve_from_message
        )
        if use_batch:
            resolved = await self.resolve_usernames(deduped)
            for cand in deduped:
                hit = resolved.get(cand.lower())
                if hit is not None and hit.user_id not in seen_ids:
                    seen_ids.add(hit.user_id)
                    out.append(hit)
                    if len(out) >= limit:
                        break
            return out

        for cand in deduped:
            hit = await self.resolve_from_message(cand)
            if hit is not None and hit.user_id not in seen_ids:
                seen_ids.add(hit.user_id)
                out.append(hit)
                if len(out) >= limit:
                    break
        return out

    async def resolve_from_message(self, text: str) -> RobloxUser | None:
        """Find the first valid Roblox account mentioned in a buyer chat message."""
        candidates = extract_roblox_username_candidates(text)
        if not candidates:
            return None
        resolved = await self.resolve_usernames(candidates)
        for cand in candidates:
            hit = resolved.get(cand.lower())
            if hit is not None:
                return hit
        return None

    async def get_authenticated_user(self, cookie: str) -> RobloxUser | None:
        """Verify `.ROBLOSECURITY` cookie and return authenticated twin account info."""
        status, data, _, _ = await self._authed_request(
            "GET",
            "https://users.roblox.com/v1/users/authenticated",
            cookie,
        )
        if status != 200 or not isinstance(data, dict):
            return None
        uid = data.get("id")
        name = str(data.get("name") or "")
        if not isinstance(uid, int) or not name:
            return None
        return RobloxUser(
            user_id=uid,
            username=name,
            display_name=str(data.get("displayName") or name),
        )

    async def list_my_private_servers(self, cookie: str) -> tuple[list[RobloxServerInfo], str]:
        """List private servers owned by the authenticated account (my-private-servers + placeId fallback)."""
        servers: list[RobloxServerInfo] = []
        last_diag = ""
        endpoints = (
            "https://games.roblox.com/v1/private-servers/my-private-servers?privateServersTab=MyPrivateServers&itemsPerPage=100",
            "https://games.roblox.com/v1/private-servers/my-private-servers?itemsPerPage=50",
            "https://games.roblox.com/v1/vip-servers/my-private-servers?itemsPerPage=100",
        )
        for base_url in endpoints:
            cursor = ""
            temp_servers: list[RobloxServerInfo] = []
            ok_endpoint = False
            for _ in range(5):
                sep = "&" if "?" in base_url else "?"
                url = f"{base_url}{sep}cursor={cursor}" if cursor else base_url
                status, data, text, _ = await self._authed_request("GET", url, cookie)
                last_diag = f"HTTP {status}: {text[:120]}"
                if status != 200 or not isinstance(data, dict):
                    break
                ok_endpoint = True
                for item in data.get("data", []) or []:
                    sid = item.get("vipServerId") or item.get("id")
                    if not isinstance(sid, int):
                        continue
                    game = item.get("game") or {}
                    raw_game = str(game.get("name") or "").strip()
                    clean_game = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", raw_game).strip()
                    clean_game = re.sub(r"\s+", " ", clean_game)
                    raw_srv_name = str(item.get("name") or "").strip()
                    display_name = clean_game or raw_game or raw_srv_name or f"VIP #{sid}"
                    temp_servers.append(
                        RobloxServerInfo(
                            vip_server_id=sid,
                            name=display_name,
                            game_name=raw_game,
                            universe_id=int(game["universeId"]) if isinstance(game.get("universeId"), int) else None,
                            invite_link=str(item.get("link") or ""),
                        )
                    )
                cursor = str(data.get("nextPageCursor") or "").strip()
                if not cursor:
                    break
            if ok_endpoint and temp_servers:
                servers = temp_servers
                break

        if servers:
            return servers, last_diag

        # Fallback: query per-place private servers API across known VIP games and filter by owner == me
        me = await self.get_authenticated_user(cookie)
        if me is None:
            return [], last_diag or "Cookie недействителен"

        seen_sids: set[int] = set()
        for game_name, place_id in KNOWN_VIP_PLACE_IDS.items():
            url = f"https://games.roblox.com/v1/games/{place_id}/private-servers?itemsPerPage=100"
            status, data, text, _ = await self._authed_request("GET", url, cookie)
            last_diag = f"games/{place_id}: HTTP {status}"
            if status != 200 or not isinstance(data, dict):
                continue
            for item in data.get("data", []) or []:
                owner_obj = item.get("owner") or {}
                owner_id = owner_obj.get("id") if isinstance(owner_obj, dict) else None
                if owner_id is None:
                    owner_id = item.get("ownerUserId")
                if owner_id != me.user_id:
                    continue
                sid = item.get("vipServerId") or item.get("id")
                if not isinstance(sid, int) or sid in seen_sids:
                    continue
                seen_sids.add(sid)
                servers.append(
                    RobloxServerInfo(
                        vip_server_id=sid,
                        name=game_name,
                        game_name=game_name,
                        universe_id=int(item["universeId"]) if isinstance(item.get("universeId"), int) else None,
                        invite_link=str(item.get("link") or ""),
                    )
                )
        return servers, last_diag

    async def get_friendship_status(
        self,
        cookie: str,
        my_user_id: int,
        target_user_id: int,
    ) -> str | None:
        status, data, _, _ = await self._authed_request(
            "GET",
            f"https://friends.roblox.com/v1/users/{int(my_user_id)}/friends/statuses?userIds={int(target_user_id)}",
            cookie,
        )
        if status != 200 or not isinstance(data, dict):
            return None
        items = data.get("data") or []
        if items and isinstance(items[0], dict):
            return str(items[0].get("status") or "")
        return None

    async def list_friend_ids(self, cookie: str, my_user_id: int) -> list[int]:
        """List all Roblox friend userIds currently connected to the twin account."""
        status, data, _, _ = await self._authed_request(
            "GET",
            f"https://friends.roblox.com/v1/users/{int(my_user_id)}/friends",
            cookie,
        )
        if status != 200 or not isinstance(data, dict):
            return []
        ids: list[int] = []
        for item in data.get("data") or []:
            if isinstance(item, dict) and isinstance(item.get("id"), int):
                ids.append(int(item["id"]))
        return ids

    async def grant_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
        """Accept incoming friend request if present, otherwise send friend request."""
        if not (cookie or "").strip():
            return RobloxActionResult(
                ok=False,
                action="friend_add",
                detail="Roblox cookie не задан — подтвердите добавление вручную",
                needs_manual=True,
            )

        me = await self.get_authenticated_user(cookie)
        if me is None:
            return RobloxActionResult(
                ok=False,
                action="friend_add",
                detail="Roblox cookie устарел или невалиден",
                needs_manual=True,
            )

        fstatus = await self.get_friendship_status(cookie, me.user_id, target_user_id)
        if fstatus == "Friends":
            return RobloxActionResult(ok=True, action="already_friends", detail=f"Уже в друзьях у @{me.username}")

        if fstatus == "RequestReceived":
            st, _, txt, cap = await self._authed_request(
                "POST",
                f"https://friends.roblox.com/v1/users/{int(target_user_id)}/accept-friend-request",
                cookie,
                json_body={},
            )
            if st == 200:
                return RobloxActionResult(ok=True, action="friend_accepted", detail=f"Принята заявка в @{me.username}")
            return RobloxActionResult(
                ok=False,
                action="friend_accept",
                detail=f"Roblox {st}: {txt[:160]}",
                needs_manual=True,
                captcha_required=cap,
            )

        if fstatus == "RequestSent":
            return RobloxActionResult(
                ok=True,
                action="friend_request_sent",
                detail=f"Заявка уже отправлена от @{me.username}",
            )

        st, _, txt, cap = await self._authed_request(
            "POST",
            f"https://friends.roblox.com/v1/users/{int(target_user_id)}/request-friendship",
            cookie,
            json_body={"friendshipOriginSourceType": "UserProfile"},
        )
        if st == 200:
            return RobloxActionResult(
                ok=True,
                action="friend_request_sent",
                detail=f"Отправлена заявка от @{me.username}",
            )
        return RobloxActionResult(
            ok=False,
            action="friend_request",
            detail="Roblox запросил капчу/подтверждение — добавьте игрока вручную" if cap else f"Roblox {st}: {txt[:160]}",
            needs_manual=True,
            captcha_required=cap,
        )

    async def unblock_user(self, cookie: str, target_user_id: int) -> bool:
        """Unblock user via Roblox user-blocking API so they can re-buy or claim review bonus."""
        if not (cookie or "").strip():
            return False
        st, _, _, _ = await self._authed_request(
            "POST",
            f"https://apis.roblox.com/user-blocking-api/v1/users/{int(target_user_id)}/unblock-user",
            cookie,
            json_body={},
        )
        return st in {200, 204}

    async def evict_via_block(self, cookie: str, target_user_id: int) -> tuple[bool, str]:
        """Briefly block then unblock a user to immediately kick them out of any active VIP server."""
        if not (cookie or "").strip():
            return False, "Нет cookie"
        st, _, txt, cap = await self._authed_request(
            "POST",
            f"https://apis.roblox.com/user-blocking-api/v1/users/{int(target_user_id)}/block-user",
            cookie,
            json_body={},
        )
        if st not in {200, 204}:
            reason = "капча/проверка при блокировке" if cap else f"block {st}: {txt[:120]}"
            return False, reason
        await asyncio.sleep(1.5)
        await self.unblock_user(cookie, target_user_id)
        return True, "кикнут из комнаты"

    async def revoke_friend(self, cookie: str, target_user_id: int) -> RobloxActionResult:
        """Evict buyer from active VIP server (block+unblock) and remove from friends."""
        if not (cookie or "").strip():
            return RobloxActionResult(ok=False, action="unfriend", detail="Нет cookie", needs_manual=True)

        evicted, evict_msg = await self.evict_via_block(cookie, target_user_id)
        st, _, txt, cap = await self._authed_request(
            "POST",
            f"https://friends.roblox.com/v1/users/{int(target_user_id)}/unfriend",
            cookie,
            json_body={},
        )
        # Roblox block already unfriends automatically in many cases (400 if not friends anymore)
        unfriended = st == 200 or (evicted and st == 400)
        if unfriended and evicted:
            return RobloxActionResult(
                ok=True,
                action="evicted_and_unfriended",
                detail="Кикнут с VIP-сервера и удалён из друзей",
            )
        if unfriended:
            return RobloxActionResult(
                ok=True,
                action="unfriend",
                detail=f"Удалён из друзей ({evict_msg})",
            )
        if evicted:
            return RobloxActionResult(
                ok=True,
                action="evicted",
                detail="Кикнут с сервера через block/unblock",
            )
        return RobloxActionResult(
            ok=False,
            action="unfriend",
            detail=f"Roblox {st}: {txt[:160]}",
            needs_manual=True,
            captcha_required=cap,
        )

    @staticmethod
    def _extract_allowed_user_ids(server_json: dict[str, Any]) -> tuple[list[int], dict[str, Any], str]:
        """Extract whitelist user IDs and structural metadata from `GET /v1/vip-servers/{id}`."""
        perms = server_json.get("permissions")
        target = perms if isinstance(perms, dict) else server_json
        key = "allowedUsers" if "allowedUsers" in target else "users"
        raw_list = target.get(key) or []
        ids: list[int] = []
        for entry in raw_list:
            if isinstance(entry, int):
                ids.append(entry)
            elif isinstance(entry, dict) and isinstance(entry.get("id"), int):
                ids.append(int(entry["id"]))
        return ids, target, key

    async def update_whitelist(
        self,
        cookie: str,
        vip_server_id: int,
        target_user_id: int,
        *,
        allow: bool,
    ) -> RobloxActionResult:
        """Add or remove a userId from a Roblox VIP server's allowed members list."""
        action = "whitelist_add" if allow else "whitelist_remove"
        if not (cookie or "").strip():
            return RobloxActionResult(ok=False, action=action, detail="Нет cookie", needs_manual=True)

        st, data, txt, cap = await self._authed_request(
            "GET",
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}",
            cookie,
        )
        if st != 200 or not isinstance(data, dict):
            return RobloxActionResult(
                ok=False,
                action=action,
                detail=f"GET vip-server {st}: {txt[:160]}",
                needs_manual=True,
                captcha_required=cap,
            )

        ids, meta, list_key = self._extract_allowed_user_ids(data)
        if allow:
            if target_user_id not in ids:
                ids.append(int(target_user_id))
        else:
            ids = [uid for uid in ids if uid != int(target_user_id)]

        payload: dict[str, Any] = {
            "friendsAllowed": bool(meta.get("friendsAllowed", True)),
            "clanAllowed": bool(meta.get("clanAllowed", False)),
            list_key: ids,
        }
        if data.get("name"):
            payload["name"] = str(data["name"])

        pst, _, ptxt, pcap = await self._authed_request(
            "PATCH",
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}/permissions",
            cookie,
            json_body=payload,
        )
        if pst == 200:
            return RobloxActionResult(
                ok=True,
                action=action,
                detail="Добавлен в Whitelist сервера" if allow else "Удалён из Whitelist сервера",
            )
        return RobloxActionResult(
            ok=False,
            action=action,
            detail=f"PATCH permissions {pst}: {ptxt[:160]}",
            needs_manual=True,
            captcha_required=pcap,
        )

    async def set_friends_allowed(
        self,
        cookie: str,
        vip_server_id: int,
        *,
        allowed: bool = True,
    ) -> RobloxActionResult:
        """Toggle `friendsAllowed` on a Roblox VIP server preserving existing members and settings."""
        if not (cookie or "").strip():
            return RobloxActionResult(ok=False, action="friends_allowed", detail="Нет cookie", needs_manual=True)

        st, data, txt, cap = await self._authed_request(
            "GET",
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}",
            cookie,
        )
        if st != 200 or not isinstance(data, dict):
            return RobloxActionResult(
                ok=False,
                action="friends_allowed",
                detail=f"GET vip-server {st}: {txt[:120]}",
                needs_manual=True,
                captcha_required=cap,
            )

        ids, meta, list_key = self._extract_allowed_user_ids(data)
        if "friendsAllowed" in meta and bool(meta.get("friendsAllowed")) == bool(allowed):
            return RobloxActionResult(ok=True, action="already_set", detail="Уже включено")

        payload: dict[str, Any] = {
            "friendsAllowed": bool(allowed),
            "clanAllowed": bool(meta.get("clanAllowed", False)),
            list_key: ids,
        }
        if data.get("name"):
            payload["name"] = str(data["name"])

        pst, _, ptxt, pcap = await self._authed_request(
            "PATCH",
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}/permissions",
            cookie,
            json_body=payload,
        )
        if pst in {200, 204}:
            return RobloxActionResult(ok=True, action="friends_enabled", detail="Friends Allowed включён")

        # Fallback top-level endpoint variant
        pst2, _, ptxt2, pcap2 = await self._authed_request(
            "PATCH",
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}",
            cookie,
            json_body={"friendsAllowed": bool(allowed)},
        )
        if pst2 in {200, 204}:
            return RobloxActionResult(ok=True, action="friends_enabled", detail="Friends Allowed включён")

        return RobloxActionResult(
            ok=False,
            action="friends_allowed",
            detail=f"PATCH {pst}/{pst2}: {(ptxt or ptxt2)[:120]}",
            needs_manual=True,
            captcha_required=pcap or pcap2,
        )

    async def fetch_vip_server_info(self, cookie: str, vip_server_id: int) -> RobloxServerInfo | None:
        """Fetch current VIP server metadata (including live `invite_link`) by ID."""
        if not (cookie or "").strip() or not vip_server_id:
            return None
        for ep in (
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}",
            f"https://games.roblox.com/v1/private-servers/{int(vip_server_id)}",
        ):
            for attempt in range(2):
                st, data, _, _ = await self._authed_request("GET", ep, cookie)
                if st == 200 and isinstance(data, dict):
                    game = data.get("game") or {}
                    uid = game.get("universeId") if isinstance(game, dict) else data.get("universeId")
                    return RobloxServerInfo(
                        vip_server_id=int(vip_server_id),
                        name=str(data.get("name") or (game.get("name") if isinstance(game, dict) else "") or f"VIP #{vip_server_id}"),
                        game_name=str((game.get("name") if isinstance(game, dict) else "") or ""),
                        universe_id=int(uid) if isinstance(uid, int) else None,
                        invite_link=str(data.get("link") or ""),
                    )
                if st in {429, 500, 502, 503, 504} and attempt == 0:
                    await asyncio.sleep(0.8)
                    continue
                break
        return None

    async def regenerate_vip_link(self, cookie: str, vip_server_id: int) -> RobloxActionResult:
        """Ask Roblox to rotate the private server join code so old links immediately stop working."""
        if not (cookie or "").strip():
            return RobloxActionResult(ok=False, action="regen_link", detail="Нет cookie", needs_manual=True)
        last_status = 500
        last_txt = ""
        last_cap = False
        for ep in (
            f"https://games.roblox.com/v1/vip-servers/{int(vip_server_id)}",
            f"https://games.roblox.com/v1/private-servers/{int(vip_server_id)}",
        ):
            st, data, txt, cap = await self._authed_request(
                "PATCH",
                ep,
                cookie,
                json_body={"newJoinCode": True},
            )
            last_status, last_txt, last_cap = st, txt, cap
            if st in {200, 204}:
                new_link = str(data.get("link") or "") if isinstance(data, dict) else ""
                if not new_link:
                    info = await self.fetch_vip_server_info(cookie, vip_server_id)
                    if info is not None and info.invite_link:
                        new_link = info.invite_link
                return RobloxActionResult(
                    ok=True,
                    action="regen_link",
                    detail="Ссылка VIP-сервера перегенерирована (старая отключена)",
                    new_invite_link=new_link,
                )
            if st not in {404, 405}:
                break
        return RobloxActionResult(
            ok=False,
            action="regen_link",
            detail="Roblox запросил капчу при обновлении ссылки" if last_cap else f"PATCH vip-server {last_status}: {last_txt[:160]}",
            needs_manual=True,
            captcha_required=last_cap,
        )


class RobloxVipService:
    """High-level coordinator uniting FunPay events, DB timers, and Roblox API."""

    def __init__(
        self,
        settings: Settings,
        store: MemoryStore,
        client: RobloxClient | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.client = client or RobloxClient()

    def get_cookie(self) -> str:
        stored = self.store.get_setting("roblox_cookie", "").strip()
        return stored or self.settings.roblox_cookie

    def set_cookie(self, cookie: str) -> None:
        self.store.set_setting("roblox_cookie", (cookie or "").strip())

    def get_review_bonus_hours(self) -> float:
        raw = self.store.get_setting("vip_review_bonus_hours", "1").strip()
        try:
            return max(0.0, float(raw))
        except ValueError:
            return 1.0

    def set_review_bonus_hours(self, hours: float) -> None:
        self.store.set_setting("vip_review_bonus_hours", str(max(0.0, float(hours))))

    def get_auto_rotate_hourly_links(self) -> bool:
        return self.store.get_setting("vip_auto_rotate_hourly", "1") == "1"

    def set_auto_rotate_hourly_links(self, enabled: bool) -> None:
        self.store.set_setting("vip_auto_rotate_hourly", "1" if enabled else "0")

    def migrate_all_to_link_mode(self, *, force: bool = False) -> tuple[int, int]:
        """Switch existing VIP servers and offer rules to link+regenerate mode."""
        if not force and self.store.get_setting("vip_migrated_to_link_v1", "") == "1":
            return 0, 0
        srv_changed = 0
        for srv in self.store.list_vip_servers():
            if srv.access_mode != "link":
                self.store.create_or_update_vip_server(
                    server_id=srv.id,
                    name=srv.name,
                    invite_link=srv.invite_link,
                    vip_server_id=srv.vip_server_id,
                    universe_id=srv.universe_id,
                    access_mode="link",
                    max_slots=srv.max_slots,
                    notes=srv.notes,
                )
                srv_changed += 1
        rule_changed = 0
        for rule in self.store.list_vip_offer_rules():
            if rule.access_mode != "link":
                self.store.set_vip_offer_rule(
                    rule.offer_id,
                    server_id=rule.server_id,
                    duration_hours=rule.duration_hours,
                    offer_title=rule.offer_title,
                    access_mode="link",
                )
                rule_changed += 1
        self.store.set_setting("vip_migrated_to_link_v1", "1")
        return srv_changed, rule_changed

    def resolve_mode(self, server: VipServerRecord, rule: VipOfferRule) -> str:
        if rule.access_mode in {"link", "friend", "whitelist"}:
            return rule.access_mode
        if server.access_mode in {"link", "friend", "whitelist"}:
            return server.access_mode
        return "link"

    async def _discover_server_meta(self, server: VipServerRecord, cookie: str) -> VipServerRecord:
        """Try to discover `vip_server_id` and `invite_link` from Roblox API for an unbound server."""
        if not cookie:
            return server
        if server.vip_server_id:
            if not server.invite_link:
                info = await self.client.fetch_vip_server_info(cookie, server.vip_server_id)
                if info is not None and info.invite_link:
                    updated = self.store.create_or_update_vip_server(
                        server_id=server.id,
                        name=server.name,
                        invite_link=info.invite_link,
                        vip_server_id=server.vip_server_id,
                        universe_id=info.universe_id or server.universe_id,
                        access_mode=server.access_mode,
                        max_slots=server.max_slots,
                        notes=server.notes,
                    )
                    if updated is not None:
                        return updated
            return server

        try:
            found, _ = await self.client.list_my_private_servers(cookie)
        except Exception as exc:
            logger.debug("Roblox server auto-discover failed for %s: %s", server.name, exc)
            return server
        if not found:
            return server

        aliases = {
            "yba": "your bizarre adventure",
            "mm2": "murder mystery 2",
            "tds": "tower defense simulator",
            "dti": "dress to impress",
            "bss": "bee swarm simulator",
            "ps99": "pet simulator 99",
            "sab": "steal a brainrot",
            "bf": "blox fruits",
        }
        target_hay = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", server.name.lower()).strip()
        for k, v in aliases.items():
            if k in target_hay and v not in target_hay:
                target_hay += f" {v}"
            elif v in target_hay and k not in target_hay:
                target_hay += f" {k}"
        tokens = [t for t in re.findall(r"[a-zа-я0-9]+", target_hay) if len(t) >= 2 and t not in {"vip", "server", "the", "for", "of"}]

        matched_info: RobloxServerInfo | None = None
        best_score = 0
        for item in found:
            cand = f"{item.name} {item.game_name}".lower()
            if cand.strip() == server.name.strip().lower():
                matched_info = item
                break
            if tokens:
                hits = sum(1 for tok in tokens if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", cand))
                needed = len(tokens) if len(tokens) <= 2 else len(tokens) - 1
                if hits >= needed and hits > best_score:
                    best_score = hits
                    matched_info = item

        if matched_info is None:
            return server

        updated = self.store.create_or_update_vip_server(
            server_id=server.id,
            name=server.name,
            invite_link=matched_info.invite_link or server.invite_link,
            vip_server_id=matched_info.vip_server_id,
            universe_id=matched_info.universe_id or server.universe_id,
            access_mode=server.access_mode,
            max_slots=server.max_slots,
            notes=server.notes,
        )
        return updated or server

    async def ensure_server_link(
        self,
        server: VipServerRecord,
        *,
        force_regen: bool = False,
    ) -> tuple[VipServerRecord, str]:
        """Return `(fresh_server, invite_link)`, fetching or regenerating from Roblox if needed."""
        fresh = self.store.get_vip_server(server.id) or server
        cookie = self.get_cookie()
        if cookie and (not fresh.vip_server_id or not fresh.invite_link):
            fresh = await self._discover_server_meta(fresh, cookie)
        if cookie and fresh.vip_server_id and (force_regen or not fresh.invite_link):
            res = await self.client.regenerate_vip_link(cookie, fresh.vip_server_id)
            if res.ok and res.new_invite_link:
                updated = self.store.create_or_update_vip_server(
                    server_id=fresh.id,
                    name=fresh.name,
                    invite_link=res.new_invite_link,
                    vip_server_id=fresh.vip_server_id,
                    universe_id=fresh.universe_id,
                    access_mode=fresh.access_mode,
                    max_slots=fresh.max_slots,
                    notes=fresh.notes,
                )
                if updated is not None:
                    fresh = updated
        return fresh, fresh.invite_link

    async def _grant_access_for_user_id(
        self,
        mode: str,
        server: VipServerRecord,
        roblox_user_id: int,
    ) -> RobloxActionResult:
        if mode == "link":
            if server.invite_link:
                return RobloxActionResult(ok=True, action="link_delivery", detail="Ссылка готова")
            return RobloxActionResult(
                ok=False,
                action="link_delivery",
                detail="Ссылка VIP-сервера не задана в настройках!",
                needs_manual=True,
            )
        cookie = self.get_cookie()
        if mode == "whitelist" and server.vip_server_id:
            return await self.client.update_whitelist(
                cookie,
                server.vip_server_id,
                roblox_user_id,
                allow=True,
            )
        return await self.client.grant_friend(cookie, roblox_user_id)

    async def _revoke_access_for_user_id(
        self,
        mode: str,
        server: VipServerRecord,
        roblox_user_id: int,
    ) -> RobloxActionResult:
        cookie = self.get_cookie()
        if mode == "whitelist" and server.vip_server_id:
            return await self.client.update_whitelist(
                cookie,
                server.vip_server_id,
                roblox_user_id,
                allow=False,
            )
        return await self.client.revoke_friend(cookie, roblox_user_id)

    async def grant_rental_access(
        self,
        rental: VipRentalRecord,
        server: VipServerRecord,
    ) -> RobloxActionResult:
        """Execute Roblox-side grant for friend/whitelist or link validation."""
        if rental.access_mode == "link":
            return await self._grant_access_for_user_id("link", server, 0)
        if rental.roblox_user_id is None:
            return RobloxActionResult(ok=False, action=rental.access_mode, detail="Не указан roblox_user_id", needs_manual=True)
        return await self._grant_access_for_user_id(rental.access_mode, server, rental.roblox_user_id)

    async def revoke_rental_access(
        self,
        rental: VipRentalRecord,
        server: VipServerRecord,
    ) -> RobloxActionResult:
        """Revoke access when timer expires: regenerate link (in link mode) AND evict/unfriend users."""
        mode = rental.access_mode
        cookie = self.get_cookie()
        fresh_srv = self.store.get_vip_server(server.id) or server
        if mode == "link":
            if cookie and not fresh_srv.vip_server_id:
                fresh_srv = await self._discover_server_meta(fresh_srv, cookie)

            # Evict any known buyer/friend accounts so AFK players are kicked immediately too
            if cookie:
                members_l = self.store.list_vip_rental_members(
                    rental.id,
                    statuses=("active", "pending_manual", "revoke_failed"),
                )
                for uid in [u for u in (rental.roblox_user_id, *(m.roblox_user_id for m in members_l)) if u]:
                    try:
                        await self.client.revoke_friend(cookie, uid)
                    except Exception:
                        pass
                for m in members_l:
                    self.store.update_vip_rental_member_status(m.id, "expired")

            if self.get_auto_rotate_hourly_links() and fresh_srv.vip_server_id and cookie:
                res = await self.client.regenerate_vip_link(cookie, fresh_srv.vip_server_id)
                if res.ok and res.new_invite_link:
                    self.store.create_or_update_vip_server(
                        server_id=fresh_srv.id,
                        name=fresh_srv.name,
                        invite_link=res.new_invite_link,
                        vip_server_id=fresh_srv.vip_server_id,
                        universe_id=fresh_srv.universe_id,
                        access_mode=fresh_srv.access_mode,
                        max_slots=fresh_srv.max_slots,
                        notes=fresh_srv.notes,
                    )
                return res
            return RobloxActionResult(ok=True, action="link_expired", detail="Срок аренды по ссылке истёк")

        members = self.store.list_vip_rental_members(
            rental.id,
            statuses=("active", "pending_manual", "revoke_failed"),
        )
        if rental.roblox_user_id is None and not members:
            return RobloxActionResult(ok=True, action="no_user", detail="UserID отсутствует")

        main_res = (
            await self._revoke_access_for_user_id(mode, server, rental.roblox_user_id)
            if rental.roblox_user_id is not None
            else RobloxActionResult(ok=True, action="no_user", detail="")
        )
        failed_details: list[str] = [] if main_res.ok else [main_res.detail]
        revoked_friends = 0
        for member in members:
            m_res = await self._revoke_access_for_user_id(mode, server, member.roblox_user_id)
            if m_res.ok:
                self.store.update_vip_rental_member_status(member.id, "expired")
                revoked_friends += 1
            else:
                self.store.update_vip_rental_member_status(member.id, "revoke_failed")
                failed_details.append(f"{member.roblox_username}: {m_res.detail}")

        if failed_details:
            return RobloxActionResult(
                ok=False,
                action=main_res.action,
                detail="; ".join(failed_details)[:220],
                needs_manual=True,
                captcha_required=main_res.captcha_required,
            )
        extra_note = f" + друзей: {revoked_friends}" if revoked_friends else ""
        return RobloxActionResult(
            ok=True,
            action=main_res.action,
            detail=f"{main_res.detail}{extra_note}",
        )

    def _bonus_promo_line(self) -> str:
        bonus_h = self.get_review_bonus_hours()
        if bonus_h <= 0:
            return ""
        return (
            f"\n🎁 Бонус: подтвердите заказ и оставьте отзыв 5★ прямо сейчас — "
            f"бот автоматически сразу добавит ещё +{format_duration_human(bonus_h)} к вашему таймеру!"
        )

    def build_expiry_buyer_message(self, rental: VipRentalRecord, server: VipServerRecord) -> str:
        """Build polite end-of-rental message reminding buyer to confirm order on FunPay."""
        bonus_h = self.get_review_bonus_hours()
        review_tail = (
            f" и оставьте отзыв 5★ — за него бот сразу вернёт доступ ещё на +{format_duration_human(bonus_h)}!"
            if not rental.review_bonus_granted and bonus_h > 0
            else "!"
        )
        return (
            f"⏱ Время аренды VIP-сервера «{server.name}» по заказу #{rental.order_id} закончилось, доступ закрыт.\n"
            f"✅ Не забудьте подтвердить выполнение заказа на FunPay{review_tail}\n"
            f"Будем рады видеть вас снова!"
        )

    async def _fulfill_rental_for_user(
        self,
        rental: VipRentalRecord,
        server: VipServerRecord,
        user: RobloxUser,
        *,
        extra_users: tuple[RobloxUser, ...] | list[RobloxUser] = (),
        prefix_line: str = "",
    ) -> dict[str, Any]:
        """Bind a resolved Roblox user (plus optional friends) to a rental and grant access."""
        now = dt.datetime.now(dt.timezone.utc).timestamp()
        updated = self.store.update_vip_rental(
            rental.id,
            roblox_username=user.username,
            roblox_user_id=user.user_id,
        )
        assert updated is not None
        res = await self.grant_rental_access(updated, server)
        dur_str = format_duration_human(updated.duration_hours)

        if res.ok:
            expires = now + (updated.duration_hours * 3600.0)
            final_rec = self.store.update_vip_rental(
                updated.id,
                status="active",
                started_at=now,
                expires_at=expires,
                last_error="",
            )
            added_friends: list[str] = []
            manual_friends: list[str] = []
            for friend in list(extra_users)[: MAX_PLAYERS_PER_RENTAL - 1]:
                if friend.user_id == user.user_id:
                    continue
                f_res = await self._grant_access_for_user_id(updated.access_mode, server, friend.user_id)
                self.store.add_vip_rental_member(
                    updated.id,
                    friend.username,
                    friend.user_id,
                    status="active" if f_res.ok else "pending_manual",
                )
                if f_res.ok:
                    added_friends.append(friend.username)
                else:
                    manual_friends.append(friend.username)

            if updated.access_mode == "friend":
                link_line = "\n📍 Как зайти: откройте игру → вкладка Servers → Private Servers → нажмите Join у сервера бота!"
            else:
                link_line = f"\n🔗 Ссылка для входа: {server.invite_link}" if server.invite_link else ""
            if res.action == "friend_request_sent":
                extra = f"📩 {res.detail} — примите заявку в Roblox, чтобы зайти на сервер!"
            elif res.action == "friend_accepted":
                extra = "✅ Заявка в друзья принята автоматически — можно заходить!"
            elif res.action == "already_friends":
                extra = "✅ Вы уже в друзьях — можно сразу заходить на сервер!"
            else:
                extra = "✅ Ваш аккаунт добавлен в Whitelist VIP-сервера — можно заходить!"

            head = f"{prefix_line}\n" if prefix_line else ""
            all_nicks = [user.username, *added_friends]
            title_nick_line = (
                f"🎮 Игроки ({len(all_nicks)}/{MAX_PLAYERS_PER_RENTAL}): {', '.join(all_nicks)} — доступ открыт!"
                if added_friends
                else f"🎮 Ник {user.username} найден!"
            )
            manual_line = (
                f"\n⏳ Друзей ({', '.join(manual_friends)}) продавец подтвердит вручную за пару минут."
                if manual_friends
                else ""
            )
            friends_hint = (
                f"\n👥 Можно ещё позвать до {MAX_PLAYERS_PER_RENTAL - 1} друзей бесплатно — просто напишите в чат «добавь друга @ник»."
                if not added_friends and updated.access_mode in {"friend", "whitelist"}
                else ""
            )
            buyer_msg = (
                f"{head}"
                f"{title_nick_line}\n"
                f"{extra}{manual_line}{link_line}\n"
                f"⏱ Аренда запущена на {dur_str} (до {format_expiry_msk(expires)})."
                f"{friends_hint}"
                f"\n⏱ Проверить остаток времени: команда /время"
                f"{self._bonus_promo_line()}"
            )
            friends_adm = f"\nКенты: {', '.join(added_friends)}" if added_friends else ""
            admin_msg = (
                f"✅ <b>Доступ к VIP выдан автоматически!</b>\n"
                f"Сервер: <b>{server.name}</b> ({dur_str})\n"
                f"Roblox: <b>{user.username}</b> (<code>{user.user_id}</code>){friends_adm}\n"
                f"Статус Roblox: {res.detail}"
            )
            return {
                "handled": True,
                "rental": final_rec,
                "server": server,
                "buyer_message": buyer_msg,
                "admin_notice": admin_msg,
                "needs_manual": bool(manual_friends),
            }

        pending_rec = self.store.update_vip_rental(
            updated.id,
            status="pending_manual",
            last_error=res.detail,
        )
        head = f"{prefix_line}\n" if prefix_line else ""
        buyer_msg = (
            f"{head}"
            f"🎮 Аккаунт {user.username} найден!\n"
            f"⏳ Продавец получил ваш ник и подтвердит вход на сервер в течение пары минут — таймер пойдёт сразу после выдачи."
        )
        profile_url = f"https://www.roblox.com/users/{user.user_id}/profile"
        admin_msg = (
            f"🚨 <b>Нужно добавить игрока вручную [VIP_RENTAL#{updated.id}]</b>\n"
            f"Причина: {res.detail}\n"
            f"Сервер: <b>{server.name}</b> · Срок: <b>{dur_str}</b>\n"
            f"Покупатель FunPay: {updated.buyer_name}\n"
            f"Roblox: <b>{user.username}</b> · <a href=\"{profile_url}\">Открыть профиль Roblox</a>\n\n"
            f"<i>Добавьте его и нажмите кнопку ниже — бот сам отпишет покупателю и включит таймер!</i>"
        )
        return {
            "handled": True,
            "rental": pending_rec,
            "server": server,
            "buyer_message": buyer_msg,
            "admin_notice": admin_msg,
            "needs_manual": True,
        }

    async def handle_new_sale(
        self,
        *,
        order_id: str,
        offer_id: int | None,
        buyer_name: str,
        buyer_chat_id: str,
        offer_title: str = "",
        quantity: int = 1,
        initial_nick: str = "",
    ) -> dict[str, Any] | None:
        """Create rental record if `offer_id` or `offer_title` matches a VIP rule.

        Multiplies rule duration by `quantity` (e.g. buying 3x of a 1h lot grants 3h).
        If `initial_nick` (from FunPay's order field) resolves in Roblox, delivers immediately.
        """
        rule = self.store.get_vip_offer_rule(offer_id) if offer_id is not None else None
        if rule is None and offer_title:
            low_title = offer_title.strip().lower()
            for candidate in self.store.list_vip_offer_rules():
                ct = candidate.offer_title.strip().lower()
                if ct and (ct == low_title or ct in low_title or low_title in ct):
                    rule = candidate
                    offer_id = candidate.offer_id
                    break
        if rule is None and offer_title:
            low_t = offer_title.lower()
            if "vip" in low_t or "вип" in low_t or "приват" in low_t:
                syn_oid = int(offer_id) if offer_id else 0
                if syn_oid:
                    self.sync_servers_from_lots_index([{"offer_id": syn_oid, "title": offer_title}], only_missing=True)
                    rule = self.store.get_vip_offer_rule(syn_oid)
                if rule is None:
                    # Fallback on-the-fly match even when FunPay offer_id wasn't resolved (e.g. 429 on order page)
                    tmp_srv_idx = [{"offer_id": 999999999, "title": offer_title}]
                    m_game = re.search(
                        r"(?:vip|вип)\s+(?:сервер\s+)?([A-Za-z0-9][A-Za-z0-9 :\-']{1,45}?)(?:\s*\||\s*$)",
                        offer_title,
                        re.IGNORECASE,
                    )
                    matched_srv = None
                    if m_game:
                        g_low = m_game.group(1).strip().lower()
                        for cand_srv in self.store.list_vip_servers():
                            if cand_srv.name.strip().lower() == g_low or g_low in cand_srv.name.strip().lower():
                                matched_srv = cand_srv
                                break
                        if matched_srv is None and g_low not in {"сервер", "server"}:
                            matched_srv = self.store.create_or_update_vip_server(
                                name=m_game.group(1).strip(),
                                access_mode="link",
                                notes="Автосоздано при покупке",
                            )
                    if matched_srv is not None:
                        rule = VipOfferRule(
                            offer_id=offer_id or 0,
                            server_id=matched_srv.id,
                            offer_title=offer_title,
                            duration_hours=self._parse_hours_from_title(offer_title) or 1.0,
                            access_mode=matched_srv.access_mode or "link",
                            updated_at=dt.datetime.now(dt.timezone.utc).timestamp(),
                        )
                    else:
                        _ = tmp_srv_idx
        if rule is None:
            return None
        server = self.store.get_vip_server(rule.server_id)
        if server is None:
            return None
        existing = self.store.get_vip_rental_by_order(order_id)
        if existing is not None or self.store.get_setting(f"vip_merged_order_{order_id}"):
            return None

        qty = max(1, int(quantity))
        total_hours = rule.duration_hours * qty
        mode = self.resolve_mode(server, rule)
        now = dt.datetime.now(dt.timezone.utc).timestamp()

        # If this buyer ALREADY has an active rental on the exact same server -> glue new hours right onto it!
        same_active = self.store.get_active_rental_by_chat(buyer_chat_id)
        if same_active is not None and same_active.server_id == server.id:
            dur_str = format_duration_human(total_hours)
            extended = self.store.extend_vip_rental(same_active.id, total_hours, mark_review_bonus=False)
            if extended is None:
                return None
            self.store.set_setting(f"vip_merged_order_{order_id}", str(same_active.id))
            link_reminder = ""
            if extended.access_mode == "link":
                server, cur_link = await self.ensure_server_link(server)
                if extended.roblox_user_id and self.get_cookie():
                    await self.client.unblock_user(self.get_cookie(), extended.roblox_user_id)
                if cur_link:
                    link_reminder = f"\n🔗 Актуальная ссылка: {cur_link}"
            exp_str = format_expiry_msk(extended.expires_at)
            rem_str = format_remaining_human(extended.expires_at, now=now)
            return {
                "rental": extended,
                "server": server,
                "buyer_message": (
                    f"🔥 Продление VIP «{server.name}» по заказу #{order_id} засчитано!\n"
                    f"⏱ Добавили ещё +{dur_str} прямо к вашей текущей аренде (итого осталось {rem_str}, до {exp_str}) — "
                    f"играть можно дальше без кика!{link_reminder}{self._bonus_promo_line()}"
                ),
                "admin_notice": (
                    f"⏱ <b>Авто-продление VIP «{server.name}» (+{dur_str})</b>\n"
                    f"Игрок: <b>{extended.roblox_username or buyer_name}</b> · Заказ <code>#{order_id}</code>\n"
                    f"Новый срок: до {exp_str}"
                ),
                "needs_manual": False,
                "extended": True,
            }

        busy_rental = self.store.get_server_busy_rental(server.id, exclude_chat_id=buyer_chat_id)
        if busy_rental is not None:
            dur_str = format_duration_human(total_hours)
            clean_initial = (initial_nick or "").strip()
            resolved_initial = (
                await self.client.resolve_from_message(clean_initial)
                if clean_initial
                else None
            )
            rental = self.store.create_vip_rental(
                order_id=order_id,
                server_id=server.id,
                offer_id=offer_id,
                buyer_name=buyer_name,
                buyer_chat_id=buyer_chat_id,
                roblox_username=resolved_initial.username if resolved_initial else "",
                roblox_user_id=resolved_initial.user_id if resolved_initial else None,
                access_mode=mode,
                duration_hours=total_hours,
                status="queued",
            )
            if rental is None:
                return None

            busy_phrase, ahead = _format_busy_eta_phrase(
                self.store,
                server.id,
                busy_rental,
                before_rental_id=rental.id,
                now=now,
            )
            pos_num = ahead + 1
            if mode == "link":
                nick_line = "\n🔗 Как только дойдёт ваша очередь, бот сразу пришлёт свежую VIP-ссылку и запустит таймер!"
            elif resolved_initial is not None:
                nick_line = (
                    f"\n✅ Ваш ник {resolved_initial.username} уже сохранён — как только дойдёт ваша очередь, "
                    "бот сам добавит вас и запустит таймер!"
                )
            else:
                nick_line = (
                    "\n✏️ Чтобы бот выдал доступ сразу после освобождения — напишите сюда ваш точный @username в Roblox!"
                )

            buyer_msg = (
                f"⏳ Сервер «{server.name}» сейчас занят {busy_phrase}.\n"
                f"Таймер по вашему заказу ({dur_str}) НЕ тикает и начнётся только после реальной выдачи доступа — "
                f"вы №{pos_num} в очереди!{nick_line}\n"
                f"Если ждать неудобно — напишите сюда «возврат», бот сам вернёт оплату."
            )
            admin_msg = (
                f"⏳ <b>VIP-сервер «{server.name}» занят — заказ #{pos_num} в очереди</b>\n"
                f"Свободно ориентировочно: <b>{busy_phrase}</b>\n"
                f"Новый покупатель: {buyer_name} ({dur_str}) · Заказ <code>#{order_id}</code>"
            )
            return {
                "rental": rental,
                "server": server,
                "buyer_message": buyer_msg,
                "admin_notice": admin_msg,
                "needs_manual": False,
                "queued": True,
            }

        if mode == "link":
            server, invite_link = await self.ensure_server_link(server)
            clean_initial = (initial_nick or "").strip()
            resolved_initial = await self.client.resolve_from_message(clean_initial) if clean_initial else None
            if resolved_initial is not None and self.get_cookie():
                await self.client.unblock_user(self.get_cookie(), resolved_initial.user_id)
            expires = now + (total_hours * 3600.0)
            status = "active" if invite_link else "pending_manual"
            rental = self.store.create_vip_rental(
                order_id=order_id,
                server_id=server.id,
                offer_id=offer_id,
                buyer_name=buyer_name,
                buyer_chat_id=buyer_chat_id,
                roblox_username=resolved_initial.username if resolved_initial else "",
                roblox_user_id=resolved_initial.user_id if resolved_initial else None,
                access_mode="link",
                duration_hours=total_hours,
                status=status,
                started_at=now if status == "active" else None,
                expires_at=expires if status == "active" else None,
            )
            if rental is None:
                return None

            dur_str = format_duration_human(total_hours)
            if invite_link:
                buyer_msg = (
                    f"🎮 VIP-сервер «{server.name}» готов!\n"
                    f"🔗 Ваша ссылка для входа: {invite_link}\n"
                    f"⏱ Доступ на: {dur_str} (до {format_expiry_msk(expires)}).\n"
                    f"📱 Если с телефона ссылка не пускает сразу — вставьте её в Safari/Chrome или Заметки и откройте (для <13 напишите «добавь в др @ваш_ник»).\n"
                    f"⏱ Проверить остаток: /время"
                    f"{self._bonus_promo_line()}"
                )
                admin_msg = (
                    f"🎮 <b>VIP-ссылка выдана автоматически</b>\n"
                    f"Сервер: <b>{server.name}</b> · Срок: <b>{dur_str}</b>\n"
                    f"Покупатель: {buyer_name}"
                    + (f" (<code>{resolved_initial.username}</code>)" if resolved_initial else "")
                    + f" · Заказ <code>#{order_id}</code>"
                )
                return {
                    "rental": rental,
                    "server": server,
                    "buyer_message": buyer_msg,
                    "admin_notice": admin_msg,
                    "needs_manual": False,
                }

            return {
                "rental": rental,
                "server": server,
                "buyer_message": f"Спасибо за заказ! VIP-сервер «{server.name}» ({dur_str}) готовится — продавец сейчас пришлёт ссылку.",
                "admin_notice": f"⚠️ У сервера <b>{server.name}</b> не указана VIP-ссылка! Заказ <code>#{order_id}</code> ждёт.",
                "needs_manual": True,
            }

        # mode in ('friend', 'whitelist'): start waiting for Roblox username or auto-fulfill from order field
        rental = self.store.create_vip_rental(
            order_id=order_id,
            server_id=server.id,
            offer_id=offer_id,
            buyer_name=buyer_name,
            buyer_chat_id=buyer_chat_id,
            access_mode=mode,
            duration_hours=total_hours,
            status="waiting_nick",
        )
        if rental is None:
            return None

        dur_str = format_duration_human(total_hours)
        clean_initial = (initial_nick or "").strip()
        if clean_initial:
            resolved_initial = await self.client.resolve_from_message(clean_initial)
            if resolved_initial is not None:
                return await self._fulfill_rental_for_user(
                    rental,
                    server,
                    resolved_initial,
                    prefix_line=f"🎮 Спасибо за аренду VIP-сервера «{server.name}» на {dur_str}!",
                )

        twin_hint = ""
        cookie = self.get_cookie()
        if mode == "friend" and cookie:
            me = await self.client.get_authenticated_user(cookie)
            if me is not None:
                twin_hint = f"\n👉 Также можете сразу кинуть заявку в друзья аккаунту <b>{me.username}</b> — так бот примет вас мгновенно!"

        plain_twin_hint = twin_hint.replace("<b>", "").replace("</b>", "")
        initial_miss = (
            f"\n⚠️ Ник из заказа («{clean_initial}») не найден в Roblox — проверьте опечатку."
            if clean_initial
            else ""
        )
        buyer_msg = (
            f"🎮 Спасибо за аренду VIP-сервера «{server.name}» на {dur_str}!{initial_miss}\n"
            f"✏️ Напишите в этот чат ваш точный @username в Roblox (именно логин, не отображаемое имя) — "
            f"и бот сразу откроет вам доступ и запустит таймер.{plain_twin_hint}"
            f"{self._bonus_promo_line()}"
        )
        admin_msg = (
            f"🎮 <b>Новая аренда VIP ({mode})</b>\n"
            f"Сервер: <b>{server.name}</b> · Срок: <b>{dur_str}</b>\n"
            f"Покупатель: {buyer_name} · Ждём его ник в чате."
        )
        return {
            "rental": rental,
            "server": server,
            "buyer_message": buyer_msg,
            "admin_notice": admin_msg,
            "needs_manual": False,
        }

    async def _add_friends_to_active_rental(
        self,
        rental: VipRentalRecord,
        server: VipServerRecord,
        text: str,
    ) -> dict[str, Any] | None:
        if rental.access_mode == "link" and not _LINK_FRIEND_FALLBACK_RE.search(text):
            return None
        grant_mode = "friend" if rental.access_mode == "link" else rental.access_mode
        existing = self.store.list_vip_rental_members(rental.id)
        used_ids = {m.roblox_user_id for m in existing}
        if rental.roblox_user_id is not None:
            used_ids.add(rental.roblox_user_id)
        slots_left = MAX_PLAYERS_PER_RENTAL - (1 + len(existing))
        if slots_left <= 0:
            return {
                "handled": True,
                "rental": rental,
                "server": server,
                "buyer_message": (
                    f"⛔ Лимит участников на одну VIP-аренду — {MAX_PLAYERS_PER_RENTAL} игрока "
                    f"(вы + {MAX_PLAYERS_PER_RENTAL - 1} друга), все слоты уже заняты!"
                ),
                "admin_notice": "",
                "needs_manual": False,
            }

        users = await self.client.resolve_many_from_message(text, limit=MAX_PLAYERS_PER_RENTAL)
        new_users = [u for u in users if u.user_id not in used_ids][:slots_left]
        if not new_users:
            if not users:
                return {
                    "handled": True,
                    "rental": rental,
                    "server": server,
                    "buyer_message": (
                        "Не нашёл такой аккаунт в Roblox 🤔\n"
                        "Пришлите точный @username (логин из профиля, не Display Name), и я сразу добавлю в друзья!"
                    ),
                    "admin_notice": "",
                    "needs_manual": False,
                }
            return {
                "handled": True,
                "rental": rental,
                "server": server,
                "buyer_message": "Этот игрок уже добавлен на вашу VIP-аренду 👍",
                "admin_notice": "",
                "needs_manual": False,
            }

        added_ok: list[str] = []
        manual_needed: list[str] = []
        for u in new_users:
            res = await self._grant_access_for_user_id(grant_mode, server, u.user_id)
            if rental.roblox_user_id is None and rental.access_mode == "link":
                rental = self.store.update_vip_rental(
                    rental.id,
                    roblox_username=u.username,
                    roblox_user_id=u.user_id,
                ) or rental
            else:
                self.store.add_vip_rental_member(
                    rental.id,
                    u.username,
                    u.user_id,
                    status="active" if res.ok else "pending_manual",
                )
            if res.ok:
                added_ok.append(u.username)
            else:
                manual_needed.append(u.username)

        total_now = 1 + len(existing) + len(new_users)
        exp_str = format_expiry_msk(rental.expires_at)
        parts: list[str] = []
        if added_ok:
            parts.append(
                f"👥 Добавили на VIP «{server.name}»: {', '.join(added_ok)}!\n"
                f"📩 Нужно принять заявку в друзья от бота и заходить через Servers → Private Servers → Join.\n"
                f"⏱ Доступ работает по вашему текущему таймеру (до {exp_str})."
            )
        if manual_needed:
            parts.append(
                f"⏳ Друзей ({', '.join(manual_needed)}) продавец подтвердит вручную в течение пары минут."
            )
        parts.append(f"Слотов занято: {total_now}/{MAX_PLAYERS_PER_RENTAL}.")

        return {
            "handled": True,
            "rental": rental,
            "server": server,
            "buyer_message": "\n".join(parts),
            "admin_notice": (
                f"👥 <b>Добавлены друзья к VIP #{rental.order_id}</b>\n"
                f"Сервер: <b>{server.name}</b> · Друзья: <b>{', '.join(u.username for u in new_users)}</b> "
                f"({total_now}/{MAX_PLAYERS_PER_RENTAL})"
            ),
            "needs_manual": bool(manual_needed),
        }

    async def process_buyer_nick_message(
        self,
        *,
        chat_id: str,
        text: str,
    ) -> dict[str, Any] | None:
        """Resolve buyer (or invited friends) Roblox nick for `waiting_nick`, `queued`, or `active` rentals."""
        rental = self.store.get_waiting_nick_rental(chat_id)
        if rental is None:
            queued = self.store.get_queued_rental_without_nick(chat_id)
            if queued is not None:
                q_server = self.store.get_vip_server(queued.server_id)
                if q_server is None:
                    return None
                q_users = await self.client.resolve_many_from_message(text, limit=MAX_PLAYERS_PER_RENTAL)
                if not q_users:
                    return None
                q_user = q_users[0]
                updated_q = self.store.update_vip_rental(
                    queued.id,
                    roblox_username=q_user.username,
                    roblox_user_id=q_user.user_id,
                )
                extra_names: list[str] = []
                for friend in q_users[1:]:
                    if friend.user_id != q_user.user_id:
                        self.store.add_vip_rental_member(
                            queued.id,
                            friend.username,
                            friend.user_id,
                            status="queued",
                        )
                        extra_names.append(friend.username)
                busy = self.store.get_server_busy_rental(q_server.id, exclude_chat_id=chat_id)
                if busy is not None:
                    busy_phrase, ahead = _format_busy_eta_phrase(
                        self.store,
                        q_server.id,
                        busy,
                        before_rental_id=queued.id,
                    )
                    q_pos = ahead + 1
                else:
                    busy_phrase = "совсем скоро"
                    q_pos = 1
                nicks_lbl = ", ".join([q_user.username, *extra_names])
                saved_prefix = (
                    f"✅ Ники ({nicks_lbl}) сохранены в очередь (№{q_pos})!"
                    if extra_names
                    else f"✅ Ник {q_user.username} сохранён в очередь (№{q_pos})!"
                )
                return {
                    "handled": True,
                    "rental": updated_q,
                    "server": q_server,
                    "buyer_message": (
                        f"{saved_prefix}\n"
                        f"⏳ Сервер «{q_server.name}» пока занят {busy_phrase} — как только дойдёт ваша очередь, "
                        f"бот сам откроет доступ на {format_duration_human(queued.duration_hours)} и запустит таймер."
                    ),
                    "admin_notice": f"📝 Игрок {nicks_lbl} указал ники для очереди №{q_pos} на «{q_server.name}».",
                    "needs_manual": False,
                }

            # If queued buyer already set main nick and now sends friend nick(s) like `@ dack6754`
            all_queued = self.store.list_vip_rentals_by_chat(chat_id, statuses=("queued",))
            if all_queued and _looks_like_friend_add_message(text):
                q_rec = all_queued[-1]
                q_srv = self.store.get_vip_server(q_rec.server_id)
                if q_srv is not None:
                    existing_m = self.store.list_vip_rental_members(q_rec.id)
                    used_ids = {m.roblox_user_id for m in existing_m}
                    if q_rec.roblox_user_id is not None:
                        used_ids.add(q_rec.roblox_user_id)
                    slots_left = MAX_PLAYERS_PER_RENTAL - (1 + len(existing_m))
                    q_users = await self.client.resolve_many_from_message(text, limit=MAX_PLAYERS_PER_RENTAL)
                    new_friends = [u for u in q_users if u.user_id not in used_ids][: max(0, slots_left)]
                    if new_friends:
                        for nf in new_friends:
                            self.store.add_vip_rental_member(q_rec.id, nf.username, nf.user_id, status="queued")
                        total_q = 1 + len(existing_m) + len(new_friends)
                        return {
                            "handled": True,
                            "rental": q_rec,
                            "server": q_srv,
                            "buyer_message": (
                                f"✅ Друг(и) {', '.join(u.username for u in new_friends)} добавлены в ваш заказ в очереди "
                                f"на «{q_srv.name}» ({total_q}/{MAX_PLAYERS_PER_RENTAL}) — добавим всех сразу как освободится сервер!"
                            ),
                            "admin_notice": "",
                            "needs_manual": False,
                        }
                    if q_users and slots_left <= 0:
                        return {
                            "handled": True,
                            "rental": q_rec,
                            "server": q_srv,
                            "buyer_message": f"⛔ Лимит — {MAX_PLAYERS_PER_RENTAL} игрока (вы + {MAX_PLAYERS_PER_RENTAL - 1} друга), все слоты в очереди уже заняты!",
                            "admin_notice": "",
                            "needs_manual": False,
                        }

            active = self.store.get_active_rental_by_chat(chat_id)
            if active is not None and (
                (active.access_mode in {"friend", "whitelist"} and _looks_like_friend_add_message(text))
                or (active.access_mode == "link" and _LINK_FRIEND_FALLBACK_RE.search(text) and extract_roblox_username_candidates(text))
            ):
                a_server = self.store.get_vip_server(active.server_id)
                if a_server is not None:
                    return await self._add_friends_to_active_rental(active, a_server, text)
            return None

        server = self.store.get_vip_server(rental.server_id)
        if server is None:
            return None

        candidates = extract_roblox_username_candidates(text)
        users = await self.client.resolve_many_from_message(text, limit=MAX_PLAYERS_PER_RENTAL)
        if not users:
            if not candidates:
                msg = (
                    "Жду ваш точный @username в Roblox (подходит аккаунт любого возраста!).\n"
                    "Напишите сюда одним словом логин вашего профиля (не Display Name), и бот сразу добавит вас в друзья 👇"
                )
            else:
                msg = (
                    "Не нашёл аккаунт Roblox с таким ником 🤔\n"
                    "Проверьте, пожалуйста, опечатку и пришлите точный @username (именно логин из профиля, без Display Name)."
                )
            return {
                "handled": True,
                "rental": rental,
                "server": server,
                "buyer_message": msg,
                "admin_notice": "",
                "needs_manual": False,
            }

        return await self._fulfill_rental_for_user(rental, server, users[0], extra_users=users[1:])

    async def activate_next_queued_rental(
        self,
        server: VipServerRecord,
        *,
        bot: Any = None,
    ) -> dict[str, Any] | None:
        """Promote the earliest non-refunded `queued` rental on `server.id` once the server becomes free."""
        server = self.store.get_vip_server(server.id) or server
        if self.store.get_server_busy_rental(server.id) is not None:
            return None

        queued = None
        for _ in range(15):
            cand = self.store.get_next_queued_rental(server.id)
            if cand is None:
                return None
            if bot is not None and callable(getattr(bot, "get_order_page", None)):
                try:
                    page = await bot.get_order_page(cand.order_id)
                    st = str(getattr(page, "order_status", "") or "").upper()
                    if "REFUNDED" in st:
                        self.store.update_vip_rental(
                            cand.id,
                            status="refunded",
                            last_error="Заказ возвращён на FunPay — пропущен в очереди",
                        )
                        for m in self.store.list_vip_rental_members(cand.id):
                            self.store.update_vip_rental_member_status(m.id, "revoked")
                        logger.info("⏭ Пропускаем возвращённый заказ #%s из очереди на «%s»", cand.order_id, server.name)
                        continue
                except Exception:
                    pass
            queued = cand
            break

        if queued is None:
            return None

        dur_str = format_duration_human(queued.duration_hours)
        now = dt.datetime.now(dt.timezone.utc).timestamp()

        if queued.access_mode == "link":
            server, invite_link = await self.ensure_server_link(server)
            if queued.roblox_user_id and self.get_cookie():
                await self.client.unblock_user(self.get_cookie(), queued.roblox_user_id)
            expires = now + (queued.duration_hours * 3600.0)
            status = "active" if invite_link else "pending_manual"
            updated = self.store.update_vip_rental(
                queued.id,
                status=status,
                started_at=now if status == "active" else None,
                expires_at=expires if status == "active" else None,
            )
            if invite_link:
                return {
                    "rental": updated,
                    "server": server,
                    "buyer_message": (
                        f"🎉 Сервер «{server.name}» освободился — ваша очередь подошла!\n"
                        f"🔗 Ваша ссылка: {invite_link}\n"
                        f"⏱ Доступ запущен на {dur_str} (до {format_expiry_msk(expires)}).\n"
                        f"📱 С телефона: вставьте ссылку в Safari/Chrome или Заметки и откройте (для <13 напишите «добавь в др @ваш_ник»)."
                        f"{self._bonus_promo_line()}"
                    ),
                    "admin_notice": (
                        f"🚀 <b>Выдана свежая VIP-ссылка из очереди</b>\n"
                        f"Сервер: <b>{server.name}</b> · Покупатель: {queued.buyer_name} ({dur_str})"
                    ),
                    "needs_manual": False,
                }
            return {
                "rental": updated,
                "server": server,
                "buyer_message": f"🎉 Сервер «{server.name}» освободился! Продавец сейчас пришлёт вам VIP-ссылку на {dur_str}.",
                "admin_notice": f"⚠️ Сервер «{server.name}» освободился для очереди #{queued.order_id}, но не указана VIP-ссылка!",
                "needs_manual": True,
            }

        if queued.roblox_user_id and queued.roblox_username:
            user = RobloxUser(
                user_id=queued.roblox_user_id,
                username=queued.roblox_username,
                display_name=queued.roblox_username,
            )
            queued_members = [
                RobloxUser(user_id=m.roblox_user_id, username=m.roblox_username, display_name=m.roblox_username)
                for m in self.store.list_vip_rental_members(queued.id, statuses=("queued",))
            ]
            return await self._fulfill_rental_for_user(
                queued,
                server,
                user,
                extra_users=queued_members,
                prefix_line=f"🎉 Сервер «{server.name}» освободился — ваша очередь подошла!",
            )

        waiting = self.store.update_vip_rental(queued.id, status="waiting_nick")
        return {
            "rental": waiting,
            "server": server,
            "buyer_message": (
                f"🎉 Сервер «{server.name}» освободился — ваша очередь на {dur_str} подошла!\n"
                f"✏️ Напишите в этот чат ваш точный @username в Roblox (именно логин), "
                f"и бот сразу откроет вам доступ и запустит таймер."
                f"{self._bonus_promo_line()}"
            ),
            "admin_notice": (
                f"🚀 <b>Очередь подошла для «{server.name}»</b>\n"
                f"Покупатель {queued.buyer_name} — запросили его @username в чат."
            ),
            "needs_manual": False,
        }

    async def confirm_manual_grant(self, rental_id: int) -> tuple[VipRentalRecord | None, VipServerRecord | None, str]:
        """Confirm manual Roblox grant from Telegram and start countdown timer."""
        rental = self.store.get_vip_rental_by_id(rental_id)
        if rental is None:
            return None, None, ""
        server = self.store.get_vip_server(rental.server_id)
        now = dt.datetime.now(dt.timezone.utc).timestamp()
        expires = now + (rental.duration_hours * 3600.0)
        updated = self.store.update_vip_rental(
            rental.id,
            status="active",
            started_at=now,
            expires_at=expires,
            last_error="",
        )
        dur_str = format_duration_human(rental.duration_hours)
        srv_name = server.name if server else "VIP"
        if rental.access_mode == "friend":
            link_line = "\n📍 Как зайти: откройте игру → вкладка Servers → Private Servers → нажмите Join!"
        else:
            link_line = f"\n🔗 Ссылка: {server.invite_link}" if (server and server.invite_link) else ""
        buyer_msg = (
            f"✅ Доступ к VIP-серверу «{srv_name}» открыт!{link_line}\n"
            f"⏱ Таймер запущен на {dur_str} (до {format_expiry_msk(expires)}). Приятной игры!"
            f"{self._bonus_promo_line()}"
        )
        return updated, server, buyer_msg

    async def process_review_bonus(
        self,
        *,
        order_id: str,
        rating: int | None,
    ) -> dict[str, Any] | None:
        """Grant automatic bonus hours when a verified VIP buyer leaves a 5-star review."""
        bonus_hours = self.get_review_bonus_hours()
        if bonus_hours <= 0:
            return None
        if rating is not None and rating < 5:
            return None

        rental = self.store.get_vip_rental_by_order(order_id)
        if rental is None:
            merged_id = self.store.get_setting(f"vip_merged_order_{order_id}", "").strip()
            if merged_id.isdigit():
                rental = self.store.get_vip_rental_by_id(int(merged_id))
        if rental is None or rental.review_bonus_granted:
            return None
        if rental.status in {"waiting_nick", "pending_manual", "queued"}:
            # Mark bonus by increasing duration; timer starts when access is granted.
            updated = self.store.extend_vip_rental(rental.id, bonus_hours, mark_review_bonus=True)
            total_lbl = format_duration_human(updated.duration_hours) if updated else format_duration_human(bonus_hours)
            return {
                "rental": updated,
                "bonus_hours": bonus_hours,
                "chat_message": (
                    f"🎁 Спасибо за отзыв! Начислили +{format_duration_human(bonus_hours)} бонусного времени "
                    f"(всего будет {total_lbl} — таймер пойдёт сразу после выдачи доступа)!"
                ),
            }

        was_revoked = rental.status in {"expired", "revoke_failed"}
        if was_revoked:
            ref_ts = rental.started_at or rental.created_at
            if (dt.datetime.now(dt.timezone.utc).timestamp() - ref_ts) > 24 * 3600:
                self.store.update_vip_rental(rental.id, review_bonus_granted=True)
                return {
                    "rental": self.store.get_vip_rental_by_id(rental.id),
                    "server": self.store.get_vip_server(rental.server_id),
                    "bonus_hours": 0.0,
                    "regrant_needed": False,
                    "chat_message": "Спасибо за 5★ отзыв! (Бонусный час доступен в течение 24ч после аренды).",
                }
            # Prevent stealing a server back if someone else is ALREADY renting it right now!
            busy_now = self.store.get_server_busy_rental(rental.server_id, exclude_chat_id=rental.buyer_chat_id)
            if busy_now is not None:
                srv = self.store.get_vip_server(rental.server_id)
                updated_q = self.store.update_vip_rental(
                    rental.id,
                    status="queued",
                    duration_hours=bonus_hours,
                    started_at=None,
                    expires_at=None,
                    reminded_at=None,
                    review_bonus_granted=True,
                )
                busy_phrase, ahead = _format_busy_eta_phrase(
                    self.store,
                    rental.server_id,
                    busy_now,
                    before_rental_id=rental.id,
                )
                return {
                    "rental": updated_q,
                    "server": srv,
                    "bonus_hours": bonus_hours,
                    "regrant_needed": False,
                    "chat_message": (
                        f"🎁 Спасибо за отзыв! Начислили бонусный +{format_duration_human(bonus_hours)} к аренде «{srv.name if srv else 'VIP'}».\n"
                        f"⏳ Сейчас сервер занят {busy_phrase} — вы №{ahead + 1} в очереди, как только освободится, бот сразу пришлёт доступ!"
                    ),
                }
        updated = self.store.extend_vip_rental(rental.id, bonus_hours, mark_review_bonus=True)
        if updated is None:
            return None

        server = self.store.get_vip_server(updated.server_id)
        regrant_ok = True
        regrant_detail = ""
        regrant_link = ""
        if was_revoked and server is not None and updated.access_mode == "link":
            if updated.roblox_user_id is not None and self.get_cookie():
                await self.client.unblock_user(self.get_cookie(), updated.roblox_user_id)
            server, regrant_link = await self.ensure_server_link(server)
            if not regrant_link:
                regrant_ok = False
        elif was_revoked and server is not None and updated.access_mode in {"friend", "whitelist"}:
            if updated.roblox_user_id is not None:
                await self.client.unblock_user(self.get_cookie(), updated.roblox_user_id)
            res = await self.grant_rental_access(updated, server)
            regrant_ok = res.ok
            regrant_detail = res.detail
            for member in self.store.list_vip_rental_members(updated.id):
                await self.client.unblock_user(self.get_cookie(), member.roblox_user_id)
                m_res = await self._grant_access_for_user_id(updated.access_mode, server, member.roblox_user_id)
                self.store.update_vip_rental_member_status(member.id, "active" if m_res.ok else "pending_manual")

        if was_revoked and not regrant_ok:
            updated = self.store.update_vip_rental(
                updated.id,
                status="pending_manual",
                started_at=None,
                expires_at=None,
                last_error=regrant_detail or "Не удалось автоматически вернуть доступ за отзыв",
            ) or updated

        dur_b = format_duration_human(bonus_hours)
        exp_str = format_expiry_msk(updated.expires_at)
        chat_msg = (
            f"🎁 Спасибо за отзыв! Продлили вашу VIP-аренду ещё на +{dur_b} (новый срок: до {exp_str})."
        )
        if was_revoked and regrant_ok and updated.access_mode == "link" and regrant_link:
            chat_msg += f"\n🔗 Новая ссылка для входа: {regrant_link}"
        elif was_revoked and regrant_ok and updated.access_mode == "friend":
            chat_msg += f" {regrant_detail or 'Заявка в друзья снова отправлена'} — заходите в игру → Servers → Private Servers → Join!"
        elif was_revoked and not regrant_ok:
            chat_msg += " Продавец сейчас вернёт доступ на сервер!"

        return {
            "rental": updated,
            "server": server,
            "bonus_hours": bonus_hours,
            "regrant_needed": was_revoked and not regrant_ok,
            "chat_message": chat_msg,
        }

    async def find_due_events(self) -> tuple[list[tuple[VipRentalRecord, VipServerRecord]], list[tuple[VipRentalRecord, VipServerRecord]]]:
        """Return `(to_remind, to_expire)` active rentals checked against current UTC time."""
        now = dt.datetime.now(dt.timezone.utc).timestamp()
        active = self.store.list_vip_rentals(statuses=("active",), limit=200)
        to_remind: list[tuple[VipRentalRecord, VipServerRecord]] = []
        to_expire: list[tuple[VipRentalRecord, VipServerRecord]] = []
        servers_cache = {s.id: s for s in self.store.list_vip_servers()}

        for rental in active:
            if rental.expires_at is None:
                continue
            server = servers_cache.get(rental.server_id)
            if server is None:
                continue
            rem = rental.expires_at - now
            if rem <= 0:
                to_expire.append((rental, server))
                continue
            lead_sec = 86400.0 if rental.duration_hours >= 72 else 600.0
            if rental.reminded_at is None and rem <= lead_sec and rental.duration_hours * 3600.0 > lead_sec:
                to_remind.append((rental, server))

        return to_remind, to_expire

    @staticmethod
    def _parse_hours_from_title(title: str) -> float | None:
        low = title.lower()
        m_days = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:дн(?:я|ей)?|д\b|day|days)", low)
        if m_days:
            return max(1.0, float(m_days.group(1).replace(",", ".")) * 24.0)
        m_hrs = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:час(?:а|ов)?|ч\b|hr|hours?)", low)
        if m_hrs:
            return max(0.5, float(m_hrs.group(1).replace(",", ".")))
        if "месяц" in low or "навсегда" in low:
            return 720.0
        if "недел" in low:
            return 168.0
        if "сутки" in low or "день" in low:
            return 24.0
        if "час" in low:
            return 1.0
        return None

    def auto_bind_offers_from_index(
        self,
        lots_index: list[dict[str, Any]],
        *,
        only_missing: bool = False,
    ) -> int:
        """Auto-bind VIP FunPay lots to matching VIP servers by game name and duration."""
        servers = self.store.list_vip_servers()
        if not servers or not lots_index:
            return 0
        has_cookie = bool(self.get_cookie())
        noise_words = {"vip", "вип", "server", "сервер", "roblox", "upd", "update", "new", "event", "christmas", "winter"}
        aliases = {
            "your bizarre adventure": "yba",
            "tower defense simulator": "tds",
            "murder mystery 2": "mm2",
            "brookhaven rp": "brookhaven",
        }
        bound_count = 0
        for item in lots_index:
            oid_raw = item.get("offer_id")
            if not oid_raw:
                continue
            oid = int(oid_raw)
            if only_missing and self.store.get_vip_offer_rule(oid) is not None:
                continue
            title = str(item.get("title") or "")
            sub_name = str(item.get("sub_name") or "")
            hay = f"{title} {sub_name}".lower()
            for k, v in aliases.items():
                if v in hay and k not in hay:
                    hay += f" {k}"
            if "vip" not in hay and "вип" not in hay and "приват" not in hay:
                continue

            best_srv = None
            best_score = 0
            for srv in servers:
                s_clean = re.sub(r"\[[^\]]*\]|\([^)]*\)", " ", srv.name.lower())
                for k, v in aliases.items():
                    if v in s_clean and k not in s_clean:
                        s_clean += f" {k}"
                tokens = [
                    tok for tok in re.findall(r"[a-zа-я0-9]+", s_clean)
                    if len(tok) >= 2 and tok not in noise_words
                ]
                if not tokens:
                    continue
                hits = sum(1 for tok in tokens if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", hay))
                needed = len(tokens) if len(tokens) <= 2 else len(tokens) - 1
                if hits >= needed:
                    score = (hits * 100) // len(tokens)
                    if score > best_score:
                        best_score = score
                        best_srv = srv
            if best_srv is None:
                continue

            hours = self._parse_hours_from_title(title) or 1.0
            if "ссылк" in hay:
                mode = "link"
            elif "друз" in hay or "friend" in hay:
                mode = "friend"
            elif best_srv.access_mode in {"link", "friend", "whitelist"}:
                if best_srv.access_mode == "whitelist" and not (best_srv.vip_server_id and has_cookie):
                    mode = "link"
                else:
                    mode = best_srv.access_mode
            else:
                mode = "link"

            self.store.set_vip_offer_rule(
                oid,
                server_id=best_srv.id,
                duration_hours=hours,
                offer_title=title,
                access_mode=mode,
            )
            bound_count += 1
        return bound_count

    def sync_servers_from_lots_index(
        self,
        lots_index: list[dict[str, Any]],
        *,
        only_missing: bool = False,
    ) -> tuple[int, int]:
        """Extract games from synced VIP FunPay lots, create missing friend-mode servers, and auto-bind all offers."""
        existing = {s.name.strip().lower(): s for s in self.store.list_vip_servers()}
        created = 0
        for item in lots_index:
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            m = re.search(r"(?:vip|вип)\s+(?:сервер\s+)?([A-Za-z0-9][A-Za-z0-9 :\-']{1,45}?)(?:\s*\||\s*$)", title, re.IGNORECASE)
            if not m:
                continue
            game_name = m.group(1).strip()
            if not game_name or game_name.lower() in {"сервер", "server"}:
                continue
            key = game_name.lower()
            if key not in existing:
                srv = self.store.create_or_update_vip_server(
                    name=game_name,
                    access_mode="link",
                    notes="Создано из каталога FunPay (режим Ссылка)",
                )
                existing[key] = srv
                created += 1
        bound = self.auto_bind_offers_from_index(lots_index, only_missing=only_missing)
        return created, bound

    async def enable_friends_allowed_everywhere(self) -> dict[str, Any]:
        """Discover all owned Roblox VIP servers and turn ON `friendsAllowed` on every one."""
        cookie = self.get_cookie()
        if not cookie:
            return {"ok": False, "error": "Roblox cookie не задан!", "total": 0, "enabled": 0, "already": 0, "failed": 0, "captcha": 0}

        found, diag = await self.client.list_my_private_servers(cookie)
        existing_by_name = {s.name.strip().lower(): s for s in self.store.list_vip_servers()}

        target_sids: list[tuple[str, int]] = []
        seen_sids: set[int] = set()

        for item in found:
            seen_sids.add(item.vip_server_id)
            target_sids.append((item.name, item.vip_server_id))
            by_id = self.store.get_vip_server_by_roblox_id(item.vip_server_id)
            by_name = existing_by_name.get(item.name.strip().lower())
            match = by_id or by_name
            if match is not None:
                self.store.create_or_update_vip_server(
                    server_id=match.id,
                    name=match.name,
                    invite_link=item.invite_link or match.invite_link,
                    vip_server_id=item.vip_server_id,
                    universe_id=item.universe_id or match.universe_id,
                    access_mode=match.access_mode,
                    notes=match.notes,
                )
            else:
                created_srv = self.store.create_or_update_vip_server(
                    name=item.name,
                    invite_link=item.invite_link,
                    vip_server_id=item.vip_server_id,
                    universe_id=item.universe_id,
                    access_mode="link",
                    notes=item.game_name,
                )
                existing_by_name[created_srv.name.strip().lower()] = created_srv

        for srv in self.store.list_vip_servers():
            if srv.vip_server_id and srv.vip_server_id not in seen_sids:
                seen_sids.add(srv.vip_server_id)
                target_sids.append((srv.name, srv.vip_server_id))

        enabled = 0
        already = 0
        failed = 0
        captcha = 0
        errors: list[str] = []
        for sname, sid in target_sids:
            res = await self.client.set_friends_allowed(cookie, sid, allowed=True)
            if res.ok:
                if res.action == "already_set":
                    already += 1
                else:
                    enabled += 1
            else:
                failed += 1
                if res.captcha_required:
                    captcha += 1
                errors.append(f"{sname}: {res.detail}")
            await asyncio.sleep(0.15)

        return {
            "ok": bool(target_sids),
            "diag": diag,
            "total": len(target_sids),
            "enabled": enabled,
            "already": already,
            "failed": failed,
            "captcha": captcha,
            "errors": errors[:5],
        }

    def build_expiry_upsell_text(self, server_id: int, lots_index: list[dict[str, Any]]) -> str:
        """Build exact duration+price upsell options for `server_id` to append to the 10-min warning."""
        price_by_oid: dict[int, str] = {}
        for item in lots_index:
            oid = item.get("offer_id")
            if oid:
                price_by_oid[int(oid)] = str(item.get("price") or "").strip()

        rules = [r for r in self.store.list_vip_offer_rules() if r.server_id == int(server_id)]
        if not rules:
            return ""
        rules.sort(key=lambda r: r.duration_hours)

        tiers: list[str] = []
        seen_hrs: set[float] = set()
        for r in rules:
            if r.duration_hours in seen_hrs or r.duration_hours > 24:
                continue
            seen_hrs.add(r.duration_hours)
            p = price_by_oid.get(r.offer_id, "")
            dur_lbl = format_duration_human(r.duration_hours)
            tiers.append(f"{dur_lbl} ({p})" if p else dur_lbl)
        if not tiers:
            return ""
        return (
            "\n🔥 Продлить без кика (часы сразу приклеятся к текущему таймеру): "
            + " · ".join(tiers[:4])
        )

    def build_chat_time_status(self, chat_id: str, *, now: float | None = None) -> str:
        """Format live remaining VIP rental time and queue ETA for `/время` in buyer's chat."""
        cur = dt.datetime.now(dt.timezone.utc).timestamp() if now is None else now
        rentals = self.store.list_vip_rentals_by_chat(
            chat_id,
            statuses=("active", "waiting_nick", "pending_manual", "queued"),
        )
        if not rentals:
            return (
                "⏱ Сейчас у вас нет активной VIP-аренды в этом чате.\n"
                "Чтобы арендовать сервер на 1ч / 3ч / 12ч / 24ч — выберите нужную игру в лотах профиля!"
            )

        servers = {s.id: s for s in self.store.list_vip_servers()}
        blocks: list[str] = []
        for r in rentals:
            srv = servers.get(r.server_id)
            sname = srv.name if srv else f"#{r.server_id}"
            dur_str = format_duration_human(r.duration_hours)

            if r.status == "active":
                rem_str = format_remaining_human(r.expires_at, now=cur)
                exp_str = format_expiry_msk(r.expires_at)
                members = self.store.list_vip_rental_members(r.id)
                all_nicks = [n for n in [r.roblox_username, *(m.roblox_username for m in members)] if n]
                squad_line = (
                    f"\n👥 Игроки ({len(all_nicks)}/{MAX_PLAYERS_PER_RENTAL}): {', '.join(all_nicks)}"
                    if all_nicks
                    else ""
                )
                bonus_h = self.get_review_bonus_hours()
                if r.review_bonus_granted:
                    bon_line = "\n🎁 Бонус +1ч за отзыв: уже начислен ✅"
                elif bonus_h > 0:
                    bon_line = f"\n🎁 Бонус +{format_duration_human(bonus_h)} за отзыв 5★: ещё доступен!"
                else:
                    bon_line = ""
                link_line = (
                    f"\n🔗 Ссылка: {srv.invite_link}"
                    if r.access_mode == "link" and srv and srv.invite_link
                    else ""
                )
                blocks.append(
                    f"🎮 VIP «{sname}» (заказ #{r.order_id})\n"
                    f"⏱ Осталось: {rem_str} (до {exp_str}){link_line}{squad_line}{bon_line}"
                )
            elif r.status == "queued":
                busy = self.store.get_server_busy_rental(r.server_id, exclude_chat_id=chat_id)
                if busy is not None:
                    eta_str, ahead = _format_busy_eta_phrase(
                        self.store,
                        r.server_id,
                        busy,
                        before_rental_id=r.id,
                        now=cur,
                    )
                    pos = ahead + 1
                else:
                    eta_str = "совсем скоро"
                    pos = 1
                nick_txt = r.roblox_username or "пока не указан (напишите @username в чат)"
                blocks.append(
                    f"⏳ Очередь №{pos} на «{sname}» ({dur_str}, заказ #{r.order_id})\n"
                    f"🕒 Освободится ориентировочно {eta_str}\n"
                    f"👤 Ник: {nick_txt}"
                )
            elif r.status == "waiting_nick":
                blocks.append(
                    f"✏️ VIP «{sname}» ({dur_str}, заказ #{r.order_id}) — ждём ваш точный @username в Roblox! "
                    f"Таймер ещё не начинался."
                )
            else:
                blocks.append(
                    f"⏳ VIP «{sname}» ({dur_str}, заказ #{r.order_id}) — продавец подтверждает доступ, таймер запустится сразу после выдачи."
                )

        return "\n\n".join(blocks)

    async def build_chat_link_resend(self, chat_id: str) -> str | None:
        """Resend active VIP link or current queue status on `/ссылка` or link-repeat request."""
        rentals = self.store.list_vip_rentals_by_chat(
            chat_id,
            statuses=("active", "queued", "waiting_nick", "pending_manual"),
        )
        if not rentals:
            return None
        servers = {s.id: s for s in self.store.list_vip_servers()}
        parts: list[str] = []
        for r in rentals:
            srv = servers.get(r.server_id)
            if srv is None:
                continue
            if r.status == "active":
                srv, link = await self.ensure_server_link(srv)
                exp_str = format_expiry_msk(r.expires_at)
                if link:
                    parts.append(
                        f"🔗 Ваша актуальная ссылка на VIP «{srv.name}» (заказ #{r.order_id}, до {exp_str}):\n"
                        f"{link}\n"
                        f"📱 С телефона: скопируйте и откройте через Safari/Chrome или Заметки (если <13 — напишите «добавь в др @ваш_ник»)."
                    )
                else:
                    parts.append(f"⏳ Ссылка на «{srv.name}» скоро будет отправлена продавцом (заказ #{r.order_id}).")
            elif r.status == "queued":
                parts.append(self.build_chat_time_status(chat_id))
                break
        return "\n\n".join(parts) if parts else None

    async def sync_roblox_vip_servers_and_links(self) -> dict[str, int]:
        """Auto-discover owned Roblox VIP servers and backfill missing `vip_server_id` / `invite_link` in DB."""
        cookie = self.get_cookie()
        if not cookie:
            return {"found": 0, "updated": 0, "created": 0}
        found, _ = await self.client.list_my_private_servers(cookie)
        if not found:
            return {"found": 0, "updated": 0, "created": 0}
        existing_by_name = {s.name.strip().lower(): s for s in self.store.list_vip_servers()}
        updated = 0
        created = 0
        for item in found:
            by_id = self.store.get_vip_server_by_roblox_id(item.vip_server_id)
            by_name = existing_by_name.get(item.name.strip().lower())
            match = by_id or by_name
            if match is not None:
                if (
                    not match.vip_server_id
                    or (item.invite_link and not match.invite_link)
                    or (item.universe_id and not match.universe_id)
                ):
                    self.store.create_or_update_vip_server(
                        server_id=match.id,
                        name=match.name,
                        invite_link=match.invite_link or item.invite_link,
                        vip_server_id=match.vip_server_id or item.vip_server_id,
                        universe_id=match.universe_id or item.universe_id,
                        access_mode=match.access_mode,
                        max_slots=match.max_slots,
                        notes=match.notes,
                    )
                    updated += 1
            else:
                created_srv = self.store.create_or_update_vip_server(
                    name=item.name,
                    invite_link=item.invite_link,
                    vip_server_id=item.vip_server_id,
                    universe_id=item.universe_id,
                    access_mode="link",
                    notes=item.game_name,
                )
                existing_by_name[created_srv.name.strip().lower()] = created_srv
                created += 1
        return {"found": len(found), "updated": updated, "created": created}

    async def cleanup_stale_friends(self, *, max_removals: int = 15) -> dict[str, int]:
        """Remove lingering Roblox friends that have no active, pending, or queued VIP rental."""
        cookie = self.get_cookie()
        if not cookie:
            return {"checked": 0, "removed": 0, "skipped": 0}
        me = await self.client.get_authenticated_user(cookie)
        if me is None:
            return {"checked": 0, "removed": 0, "skipped": 0}

        friend_ids = await self.client.list_friend_ids(cookie, me.user_id)
        if not friend_ids:
            return {"checked": 0, "removed": 0, "skipped": 0}

        now = dt.datetime.now(dt.timezone.utc).timestamp()
        protected: set[int] = {me.user_id}
        active_rentals = self.store.list_vip_rentals(
            statuses=("active", "waiting_nick", "pending_manual", "queued"),
            limit=300,
        )
        for r in active_rentals:
            if r.roblox_user_id is not None:
                protected.add(r.roblox_user_id)
            for m in self.store.list_vip_rental_members(r.id):
                protected.add(m.roblox_user_id)

        # Also keep recently expired (<10m) to avoid racing with in-flight revocation
        for r in self.store.list_vip_rentals(statuses=("expired", "revoked"), limit=100):
            if (now - r.updated_at) < 600:
                if r.roblox_user_id is not None:
                    protected.add(r.roblox_user_id)
                for m in self.store.list_vip_rental_members(r.id):
                    protected.add(m.roblox_user_id)

        stale = [uid for uid in friend_ids if uid not in protected][:max_removals]
        removed = 0
        for uid in stale:
            res = await self.client.revoke_friend(cookie, uid)
            if res.ok:
                removed += 1
            await asyncio.sleep(0.35)
        return {"checked": len(friend_ids), "removed": removed, "skipped": len(friend_ids) - len(stale)}

    async def process_refund_request(
        self,
        *,
        chat_id: str,
        bot: Any,
        dry_run: bool = False,
    ) -> dict[str, Any] | None:
        """Auto-refund unstarted VIP orders (`queued`/`waiting_nick`/`pending_manual`) and drop them from queue."""
        rentals = self.store.list_vip_rentals_by_chat(
            chat_id,
            statuses=("queued", "waiting_nick", "pending_manual", "active"),
        )
        if not rentals:
            return None

        refundable = [
            r for r in rentals
            if r.status in {"queued", "waiting_nick", "pending_manual"} and r.started_at is None
        ]
        if not refundable:
            active_r = next((r for r in rentals if r.status == "active"), None)
            if active_r is not None:
                srv = self.store.get_vip_server(active_r.server_id)
                sname = srv.name if srv else f"#{active_r.server_id}"
                return {
                    "refunded": False,
                    "already_active": True,
                    "rental": active_r,
                    "buyer_message": (
                        f"Доступ к VIP-серверу «{sname}» по заказу #{active_r.order_id} уже был выдан, "
                        "поэтому авто-возврат невозможен. Передал ваш запрос продавцу NFDOJFDSFI — он посмотрит детали."
                    ),
                    "admin_notice": (
                        f"⚠️ <b>Запрос возврата на УЖЕ АКТИВНЫЙ VIP #{active_r.order_id}</b>\n"
                        f"Сервер: <b>{sname}</b> · Игрок: <b>{active_r.roblox_username or active_r.buyer_name}</b>\n"
                        f"<i>Бот авто-возврат не делал (доступ уже выдан) — проверьте вручную.</i>"
                    ),
                }
            return None

        servers = {s.id: s for s in self.store.list_vip_servers()}
        refunded_ids: list[str] = []
        failed_ids: list[str] = []
        last_rec = refundable[-1]

        for r in refundable:
            srv = servers.get(r.server_id)
            sname = srv.name if srv else f"#{r.server_id}"
            ok = False
            if dry_run:
                ok = True
            else:
                try:
                    already_refunded = False
                    if hasattr(bot, "get_order_page"):
                        page = await bot.get_order_page(r.order_id)
                        st = str(getattr(page, "order_status", "") or "").upper()
                        if "REFUNDED" in st or "CLOSED" in st:
                            already_refunded = True
                    if already_refunded:
                        ok = True
                    elif hasattr(bot, "refund"):
                        ok = bool(await bot.refund(r.order_id))
                except Exception as exc:
                    logger.warning("Auto-refund failed for order %s: %s", r.order_id, exc)
                    ok = False

            if ok:
                last_rec = self.store.update_vip_rental(
                    r.id,
                    status="refunded",
                    last_error="Авто-возврат по запросу покупателя",
                ) or r
                for m in self.store.list_vip_rental_members(r.id):
                    self.store.update_vip_rental_member_status(m.id, "revoked")
                refunded_ids.append(f"#{r.order_id} («{sname}»)")
            else:
                failed_ids.append(f"#{r.order_id} («{sname}»)")

        if refunded_ids and not failed_ids:
            orders_txt = ", ".join(refunded_ids)
            return {
                "refunded": True,
                "rental": last_rec,
                "buyer_message": (
                    f"✅ По вашему запросу оформили возврат по заказу {orders_txt} и убрали вас из очереди ожидания. "
                    f"Деньги вернутся на ваш баланс FunPay!"
                ),
                "admin_notice": (
                    f"💸 <b>Бот сам оформил возврат и убрал из очереди</b>\n"
                    f"Заказ(ы): <b>{orders_txt}</b> · Покупатель: {last_rec.buyer_name}"
                ),
            }

        if refunded_ids and failed_ids:
            return {
                "refunded": True,
                "rental": last_rec,
                "buyer_message": (
                    f"✅ Вернули оплату и сняли с очереди по {', '.join(refunded_ids)}. "
                    f"По {', '.join(failed_ids)} не получилось автоматически — передал продавцу NFDOJFDSFI!"
                ),
                "admin_notice": (
                    f"⚠️ <b>Частичный авто-возврат</b>\n"
                    f"Успешно: {', '.join(refunded_ids)}\nОшибка (нужно вручную): {', '.join(failed_ids)}"
                ),
            }

        return {
            "refunded": False,
            "rental": last_rec,
            "buyer_message": (
                f"Не удалось автоматически оформить возврат по {', '.join(failed_ids)} — "
                f"уже передал запрос продавцу NFDOJFDSFI, он отменит заказ вручную."
            ),
            "admin_notice": (
                f"🚨 <b>Нужен ручной возврат по {', '.join(failed_ids)}</b>\n"
                f"Покупатель {last_rec.buyer_name} попросил возврат, но API FunPay не подтвердил отмену."
            ),
        }

