#!/usr/bin/env python3
"""Run RFAS callbacks with the MMORF AiZynthFinder backend."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from mmorf.agents.accept_reject import AcceptReject
from mmorf.agents.pruning import Pruning
from mmorf.llms.local import Qwen30BInstruct
from mmorf.search.aizynthfinder import AiZynthFinder


ROOT = Path(__file__).resolve().parents[1]


def dataset_item(prefix, index):
    products = (ROOT / "data" / f"{prefix}_products.txt").read_text().splitlines()
    tasks = (ROOT / "data" / f"{prefix}_tasks.txt").read_text().splitlines()
    if not 1 <= index <= min(len(products), len(tasks)):
        raise ValueError(f"index must be between 1 and {min(len(products), len(tasks))}")
    return products[index - 1], tasks[index - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True, help="1-based SureChEMBL dataset row")
    parser.add_argument("--dataset-prefix", default="surechembl")
    parser.add_argument("--aizynth-config", type=Path, default=ROOT / "data/aizynthfinder/config_emolecules.yml")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("rfas_aizynth.json"))
    args = parser.parse_args()

    load_dotenv("/users/PCON0041/frazierbaker/retro_replanner/.env")
    load_dotenv(ROOT / ".env")
    os.environ["VLLM_URL"] = "https://vllm.frazierbaker.com"
    os.environ.setdefault("VLLM_API_KEY", "EMPTY")
    llm = Qwen30BInstruct()
    llm.setup_model()
    product, context = dataset_item(args.dataset_prefix, args.index)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    search = AiZynthFinder(config=args.aizynth_config, output=str(args.output.with_suffix("")) + "_cache")

    def route_callback(node, route, search):
        if AcceptReject.create_callback(llm)(node, route, search):
            return True
        rejected = search.rejected_routes[-5:]
        routes = [item["reactions"] for item in rejected]
        agent = Pruning(llm=llm)
        agent.setup_memory(search.target_mol, routes, step_limit=3, context=search.task_context, search=search, reset=True)
        agent.loop(search.target_mol, routes, context=search.task_context, step_limit=3, reset=False)
        search.restrictions = agent.memory["restrictions"]
        search.revise_restrictions()
        return False

    search.interrupt_mgr.register("simulation_complete", lambda **_: True)
    search.interrupt_mgr.register("route_found", route_callback)
    route = search(product, context=context, iteration_limit=args.iterations, top_n=args.top_n)
    args.output.write_text(json.dumps(route, indent=2) + "\n")
    print(route)


if __name__ == "__main__":
    main()
