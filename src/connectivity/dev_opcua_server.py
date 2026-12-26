"""In-process localhost-only simulated OPC UA test server (Phase 2G.2).

Runs strictly on 127.0.0.1 for local pilot testing and automated integration tests.
Clearly labels all exposed telemetry as simulated; never connects to physical machinery.
"""

from __future__ import annotations

from datetime import datetime, timezone
import socket
from typing import Any

from asyncua import ua
from asyncua.sync import Server as SyncOPCUAServer


def _find_free_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class DevSimulatedOPCUAServer:
    """In-process simulated OPC UA server bound strictly to 127.0.0.1."""

    def __init__(self, port: int = 0) -> None:
        self.host = "127.0.0.1"
        self.port = int(port) if port > 0 else _find_free_localhost_port()
        self.endpoint = f"opc.tcp://{self.host}:{self.port}/freeopcua/server/"
        self._server: SyncOPCUAServer | None = None
        self._nodes: dict[str, Any] = {}
        self._running = False
        self._step = 0

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> str:
        """Start the localhost-only simulated OPC UA server and register test nodes."""
        if self._running and self._server is not None:
            return self.endpoint

        server = SyncOPCUAServer()
        try:
            server.set_endpoint(self.endpoint)
            server.set_server_name("Simulated Industrial AI Pilot OPC UA Server")

            idx = server.register_namespace("urn:machine-health-agent:dev-opcua-pilot")
            objects = server.nodes.objects
            sim_folder = objects.add_object(idx, "SimulatedAssets")

            now = datetime.now(timezone.utc)
            motor_temp = sim_folder.add_variable(
                ua.NodeId("Motor_01.Temperature", idx),
                "Motor_01_Temperature_Simulated",
                ua.Variant(61.5, ua.VariantType.Double),
            )
            pump_flow = sim_folder.add_variable(
                ua.NodeId("Pump_01.FlowRate", idx),
                "Pump_01_FlowRate_Simulated",
                ua.Variant(120.4, ua.VariantType.Double),
            )

            # Explicitly mark nodes as read-only for clients (simulated data only)
            motor_temp.set_writable(False)
            pump_flow.set_writable(False)

            server.start()
            self._server = server
            self._nodes = {
                f"ns={idx};s=Motor_01.Temperature": motor_temp,
                f"ns={idx};s=Pump_01.FlowRate": pump_flow,
            }
            self._running = True

            # Ensure initial SourceTimestamp is populated
            self._write_simulated_sample(f"ns={idx};s=Motor_01.Temperature", 61.5, now)
            self._write_simulated_sample(f"ns={idx};s=Pump_01.FlowRate", 120.4, now)
            return self.endpoint
        except Exception:
            try:
                server.stop()
            except Exception:
                pass
            self._server = None
            self._nodes = {}
            self._running = False
            raise

    def _write_simulated_sample(self, node_id: str, value: float, ts: datetime) -> None:
        node = self._nodes.get(node_id)
        if node is None:
            return
        dv = ua.DataValue(
            Value=ua.Variant(float(value), ua.VariantType.Double),
            StatusCode=ua.StatusCode(ua.StatusCodes.Good),
            SourceTimestamp=ts,
        )
        node.write_value(dv)

    def step_simulated_values(self) -> None:
        """Update simulated test nodes with deterministic values and fresh UTC timestamps."""
        if not self._running:
            return
        self._step += 1
        now = datetime.now(timezone.utc)
        temp = 61.5 + 0.2 * (self._step % 4)
        flow = 120.4 + 0.3 * (self._step % 4)
        for nid in list(self._nodes.keys()):
            if nid.endswith("Motor_01.Temperature"):
                self._write_simulated_sample(nid, temp, now)
            elif nid.endswith("Pump_01.FlowRate"):
                self._write_simulated_sample(nid, flow, now)

    def get_node_ids(self) -> list[str]:
        return sorted(self._nodes.keys())

    def stop(self) -> None:
        """Stop the local simulated OPC UA server cleanly."""
        srv = self._server
        self._server = None
        self._nodes = {}
        self._running = False
        if srv is not None:
            try:
                srv.stop()
            except Exception:
                pass
