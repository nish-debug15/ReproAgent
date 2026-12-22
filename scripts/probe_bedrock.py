"""M0 diagnostic script: probe Amazon Bedrock availability, invocation, and usage fields.

Usage:
    python scripts/probe_bedrock.py
    python scripts/probe_bedrock.py --region us-east-1 --models us.amazon.ergo-1.0 us.amazon.nova-micro-v1:0
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe Bedrock model invocation access.")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "us.amazon.ergo-1.0",
            "global.amazon.ergo-1.0",
            "us.amazon.nova-micro-v1:0",
        ],
    )
    args = parser.parse_args()

    try:
        import boto3
    except ImportError:
        print("ERROR: boto3 not installed. Install with: pip install -e '.[bedrock]'")
        return 1

    try:
        sts = boto3.client("sts")
        ident = sts.get_caller_identity()
        print(f"AWS identity: {ident.get('Arn')} (account {ident.get('Account')})")
    except Exception as exc:
        print(f"AUTH ERROR: {exc}")
        print("Tip: run 'aws login' to refresh your local session.")
        return 1

    client = boto3.client("bedrock-runtime", region_name=args.region)
    print(f"Region: {args.region}\n")

    any_ok = False
    for model_id in args.models:
        max_tokens = 2048 if "ergo" in model_id else 64
        try:
            resp = client.converse(
                modelId=model_id,
                messages=[{"role": "user", "content": [{"text": "Reply briefly: 17 * 23 = ?"}]}],
                inferenceConfig={"maxTokens": max_tokens},
            )
            any_ok = True
            usage = resp.get("usage", {})
            print(f"OK   | {model_id}")
            print("       stopReason:", resp.get("stopReason"))
            print("       usage:     ", json.dumps(usage))
        except Exception as exc:
            msg = str(exc).replace("\n", " ")
            print(f"FAIL | {model_id}")
            print(f"       {msg[:220]}")
    return 0 if any_ok else 1


if __name__ == "__main__":
    sys.exit(main())
