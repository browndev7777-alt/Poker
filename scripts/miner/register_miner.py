"""Burn-register a coldkey/hotkey pair on a Bittensor subnet.

Usage:

    /root/Poker/miner_env/bin/python /root/Poker/scripts/miner/register_miner.py \
        --wallet.name Juker126 --wallet.hotkey miner3 --netuid 126

You will be prompted (getpass) for the coldkey password.
Costs the current burn cost (recycle) on the target subnet.
Refuses to proceed if the hotkey is already registered.
"""
from __future__ import annotations

import argparse
import sys

import bittensor as bt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wallet.name", dest="wallet_name", required=True)
    parser.add_argument("--wallet.hotkey", dest="hotkey_name", required=True)
    parser.add_argument("--netuid", type=int, required=True)
    parser.add_argument("--subtensor.network", dest="network", default="finney")
    args = parser.parse_args()

    print(f"Wallet : {args.wallet_name} / {args.hotkey_name}")
    print(f"Subnet : {args.netuid}")
    print(f"Network: {args.network}")
    print()

    wallet = bt.Wallet(name=args.wallet_name, hotkey=args.hotkey_name)
    print(f"Hotkey ss58 : {wallet.hotkey.ss58_address}")
    print(f"Coldkey ss58: {wallet.coldkeypub.ss58_address}")
    print()

    sub = bt.Subtensor(network=args.network)

    if sub.is_hotkey_registered_on_subnet(
        hotkey_ss58=wallet.hotkey.ss58_address, netuid=args.netuid
    ):
        print(f"Already registered on netuid {args.netuid}. Nothing to do.")
        return 0

    cost = sub.recycle(args.netuid)
    bal = sub.get_balance(wallet.coldkeypub.ss58_address)
    n_uids = len(sub.metagraph(args.netuid, lite=True).uids)
    print(f"Burn cost   : {cost}")
    print(f"Free balance: {bal}")
    print(f"Subnet size : {n_uids} (full subnets evict the lowest-immunity miner)")
    print()

    confirm = input("Type YES to proceed with burned_register: ").strip()
    if confirm != "YES":
        print("Aborted.")
        return 1

    print("\nUnlocking coldkey (you will be prompted)...")
    wallet.unlock_coldkey()

    print("Submitting burned_register extrinsic...")
    resp = sub.burned_register(
        wallet=wallet,
        netuid=args.netuid,
        wait_for_inclusion=True,
        wait_for_finalization=True,
    )
    print(f"Extrinsic response: {resp}")

    if not getattr(resp, "success", False):
        print("Registration FAILED.")
        return 2

    new_uid = sub.get_uid_for_hotkey_on_subnet(
        hotkey_ss58=wallet.hotkey.ss58_address, netuid=args.netuid
    )
    print(f"\nSuccess! {args.hotkey_name} is now uid={new_uid} on netuid {args.netuid}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
