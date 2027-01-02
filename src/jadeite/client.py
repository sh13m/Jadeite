"""RiichiLab WebSocket client."""

import argparse
import asyncio
import json
import os
import sys
from typing import Any

import websockets
from dotenv import load_dotenv
from riichienv import Observation
from websockets.exceptions import ConnectionClosed, InvalidStatus

from jadeite.agent import JadeiteAgent, NewPolicy, load_policy

VALIDATE_URL = "wss://game.riichi.dev/ws/validate"
RANKED_URL = "wss://game.riichi.dev/ws/ranked"


def parse_message(raw: str | bytes) -> dict[str, Any] | None:
    """Parse a WebSocket text frame into a JSON object."""
    if isinstance(raw, bytes):
        return None
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object, got {type(payload).__name__}")
    return payload


def action_response(agent: JadeiteAgent, msg: dict[str, Any]) -> dict[str, Any]:
    """Choose an action for a request_action message."""
    observation = msg.get("observation")
    if not isinstance(observation, str):
        raise TypeError("request_action is missing a serialized observation")

    obs = Observation.deserialize_from_base64(observation)
    action = agent.act(obs)
    payload = json.loads(action.to_mjai())
    if not isinstance(payload, dict):
        raise TypeError("action.to_mjai() did not return a JSON object")

    request_id = msg.get("request_id")
    if request_id is not None:
        payload["request_id"] = request_id
    return payload


async def play_one_game(
    url: str,
    token: str,
    new_policy: NewPolicy,
    *,
    wait_for_validation: bool,
) -> None:
    """Connect, play a single game, and disconnect."""
    headers = {"Authorization": f"Bearer {token}"}
    agent: JadeiteAgent | None = None

    async with websockets.connect(
        url,
        additional_headers=headers,
        ping_interval=20,
        ping_timeout=60,
    ) as ws:
        async for raw in ws:
            msg = parse_message(raw)
            if msg is None:
                continue

            error = msg.get("error")
            if error is not None:
                raise RuntimeError(str(error))

            match msg.get("type"):
                case "start_game":
                    seat = int(msg.get("id", 0))
                    agent = JadeiteAgent(seat, new_policy())
                    game_uuid = msg.get("game_uuid")
                    print(f"start_game seat={seat} game_uuid={game_uuid}", flush=True)
                case "request_action":
                    if agent is None:
                        raise RuntimeError("received request_action before start_game")
                    await ws.send(json.dumps(action_response(agent, msg)))
                case "action_ack":
                    status = msg.get("status")
                    if status not in (None, "accepted"):
                        print(f"action_ack: {msg}", file=sys.stderr, flush=True)
                case "validation_result":
                    print(json.dumps(msg), flush=True)
                    return
                case "end_game":
                    print(f"end_game scores={msg.get('scores')}", flush=True)
                    if not wait_for_validation:
                        return
                case _:
                    continue


async def run(mode: str, token: str, new_policy: NewPolicy, *, games: int) -> None:
    """Play validation or ranked games."""
    url = VALIDATE_URL if mode == "validate" else RANKED_URL
    wait_for_validation = mode == "validate"
    total = 1 if mode == "validate" else games

    for game_index in range(total):
        if mode != "validate":
            print(
                f"queueing ranked game {game_index + 1}/{total}",
                flush=True,
            )
        await play_one_game(
            url,
            token,
            new_policy,
            wait_for_validation=wait_for_validation,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Connect Jadeite to RiichiLab.")
    parser.add_argument(
        "--mode",
        choices=("validate", "ranked"),
        default="validate",
        help="validate a pending bot, or join ranked matchmaking",
    )
    parser.add_argument(
        "--loop",
        type=int,
        default=1,
        metavar="N",
        help="number of ranked games to play (default: 1)",
    )
    args = parser.parse_args(argv)
    if args.loop < 1:
        parser.error("--loop must be at least 1")
    return args


def main() -> None:
    """Load the bot token and run the client."""
    load_dotenv()
    args = parse_args()
    token = os.environ.get("RIICHI_BOT_TOKEN")
    if not token:
        raise SystemExit("RIICHI_BOT_TOKEN is not set")

    new_policy = load_policy()
    try:
        asyncio.run(run(args.mode, token, new_policy, games=args.loop))
    except InvalidStatus as exc:
        raise SystemExit(f"connection failed: {exc}") from exc
    except ConnectionClosed as exc:
        raise SystemExit(f"connection closed: {exc}") from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
