"""PY-0002-W3-04: Integrate Team Subsystems and Setup Local Execution.

Root entry point importing and exercising interfaces from Parts 1, 2, 3, and 4
for the BiteSpeed Logistics - Operational Intelligence System.
"""

from part1_ml_delay.predict_service import predict_delay_risk
from part2_agentic_support import dispatch_tool_call, process_tool_calls
from part3_python_oop.engine import OrderManager, run_end_to_end_demo
from part4_sql_analytics import build_database, run_sql_analytics


def main() -> None:
    """Verify subsystem interfaces and execute the end-to-end integration demo."""
    _ = (predict_delay_risk, dispatch_tool_call, process_tool_calls, OrderManager, build_database, run_sql_analytics)
    run_end_to_end_demo(verbose=True)


if __name__ == "__main__":
    main()
