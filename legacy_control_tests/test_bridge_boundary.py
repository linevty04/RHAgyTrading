"""Legacy adapter regressions; all MCP and paper dispatches are mocked."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).parents[1]/'Options_Trading_Campaign'))
from rh_options_bridge import RobinhoodOptionsBridge,BridgeConnectionError


class BridgeBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.bridge=object.__new__(RobinhoodOptionsBridge)
        self.bridge.requested_mode='live'
        self.bridge.active_mode='live'
        self.bridge.is_live=True
        self.bridge.live_orders_enabled=True
        self.bridge.req_id=10
        self.bridge.account_number='test-account'
        self.bridge.paper_broker=Mock()
        self.bridge.feed=Mock()
        self.bridge._send_raw_jsonrpc=Mock(return_value={'error':{'code':-1}})

    def assert_no_paper_calls(self):
        self.assertEqual(self.bridge.paper_broker.mock_calls,[])
        self.assertEqual(self.bridge.feed.mock_calls,[])

    def test_auto_connection_failure_does_not_select_sim(self):
        self.bridge.requested_mode='auto'
        self.bridge._probe_mcp_server=Mock(side_effect=RuntimeError('unavailable'))
        with self.assertRaises(BridgeConnectionError):self.bridge._initialize_bridge()
        self.assert_no_paper_calls()

    def test_disconnected_live_source_does_not_select_sim(self):
        self.bridge.is_live=False
        with self.assertRaises(BridgeConnectionError):self.bridge.get_equity_quote('F')
        self.assert_no_paper_calls()

    def test_failed_live_quote_does_not_generate_prices(self):
        with self.assertRaises(RuntimeError):self.bridge.get_quotes(['contract-1'])
        self.assert_no_paper_calls()

    def test_failed_cancellation_does_not_report_paper_success(self):
        with self.assertRaises(BridgeConnectionError):self.bridge.cancel_order('test-order')
        self.assert_no_paper_calls()

    def test_failed_order_history_does_not_return_paper_history(self):
        with self.assertRaises(BridgeConnectionError):self.bridge.get_orders()
        self.assert_no_paper_calls()

    def test_failed_placement_does_not_create_paper_order(self):
        with self.assertRaises(RuntimeError):
            self.bridge.place_order({'quantity':1,'price':1,'legs':[{'option_id':'contract-1','side':'buy','position_effect':'open'}]})
        self.assert_no_paper_calls()

    def test_tool_error_is_not_treated_as_data(self):
        with self.assertRaises(BridgeConnectionError):self.bridge._extract_result_data({'isError':True})


if __name__=='__main__':unittest.main()
