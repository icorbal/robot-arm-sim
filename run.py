#!/usr/bin/env python3
"""Entry point for the Robot Arm Simulator (RASim)."""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from src.api import app, set_simulation
from src.sim import Simulation


def setup_logging(level: str = "INFO") -> None:
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Robot Arm Simulator (RASim)")
    parser.add_argument(
        "--port", type=int, default=8100,
        help="API server port (default: 8100)"
    )
    parser.add_argument(
        "--scene", type=str, default="configs/scenes/blocks.yaml",
        help="Path to scene config YAML"
    )
    parser.add_argument(
        "--arm", type=str, default="configs/panda.yaml",
        help="Path to arm config YAML"
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Enable MuJoCo visualization (requires display)"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="API server host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()
    setup_logging(args.log_level)

    logger = logging.getLogger(__name__)
    logger.info("Starting Robot Arm Simulator (RASim)")

    # Validate config files exist
    if not Path(args.scene).exists():
        logger.error(f"Scene config not found: {args.scene}")
        sys.exit(1)
    if not Path(args.arm).exists():
        logger.error(f"Arm config not found: {args.arm}")
        sys.exit(1)

    # Initialize simulation
    try:
        sim = Simulation(
            arm_config_path=args.arm,
            scene_config_path=args.scene,
            visualize=args.visualize,
        )
        set_simulation(sim)
        logger.info("Simulation initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize simulation: {e}")
        sys.exit(1)

    # Start API server
    logger.info(f"Starting API server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
