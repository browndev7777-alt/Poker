"""Burn-register Juker126/miner2 on netuid 126.

Run interactively in your terminal:

    /root/Poker/miner_env/bin/python /root/Poker/scripts/miner/register_miner2.py

You will be prompted for the coldkey password (NaCl getpass).
Costs ~tau 0.0005 (the current burn cost on netuid 126).
"""
from __future__ import annotations

import sys

import bittensor as bt


WALLET_NAME = "Juker126"
HOTKEY_NAME = "miner2"
NETUID = 126
NETWORK = "finney"


def main() -> int:
    print(f"Wallet : {WALLET_NAME} / {HOTKEY_NAME}")
    print(f"Subnet : {NETUID}")
    print(f"Network: {NETWORK}")
    print()

    wallet = bt.Wallet(name=WALLET_NAME, hotkey=HOTKEY_NAME)
    print(f"Hotkey ss58 : {wallet.hotkey.ss58_address}")
    print(f"Coldkey ss58: {wallet.coldkeypub.ss58_address}")
    print()

    sub = bt.Subtensor(network=NETWORK)

    if sub.is_hotkey_registered_on_subnet(
        hotkey_ss58=wallet.hotkey.ss58_address, netuid=NETUID
    ):
        print(f"Already registered on netuid {NETUID}. Nothing to do.")
        return 0

    cost = sub.recycle(NETUID)
    bal = sub.get_balance(wallet.coldkeypub.ss58_address)
    print(f"Burn cost   : {cost}")
    print(f"Free balance: {bal}")
    print(f"Subnet size : {len(sub.metagraph(NETUID, lite=True).uids)} / 256 (full subnets evict lowest-immunity miner)")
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
        netuid=NETUID,
        wait_for_inclusion=True,
        wait_for_finalization=True,
    )
    print(f"Extrinsic response: {resp}")

    if not getattr(resp, "success", False):
        print("Registration FAILED.")
        return 2

    new_uid = sub.get_uid_for_hotkey_on_subnet(
        hotkey_ss58=wallet.hotkey.ss58_address, netuid=NETUID
    )
    print(f"\nSuccess! miner2 is now uid={new_uid} on netuid {NETUID}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
