"""共享信道处理器及同向离线对端。"""

from .resources import ResourcePlan, plan_resources
from .offline import OfflineSlot, SlotTrace

__all__ = ["ResourcePlan", "plan_resources", "OfflineSlot", "SlotTrace",
           "pdsch_tx", "pusch_rx", "pusch_tx_offline", "pdsch_rx_offline"]


def pdsch_tx(tb, cfg):
    """下行打包 TB → 端口网格。"""
    if isinstance(cfg, dict) and cfg.get('nof_layers') == 2 and 'nof_ports' in cfg:
        from .dl import _pdsch_tx_2x2
        return _pdsch_tx_2x2(tb, cfg)
    from .dl import pdsch_tx as transmit
    return transmit(tb, cfg)


def pusch_rx(grid, cfg):
    """上行接收网格 → TB、CRC 和 UCI。"""
    from .ul import pusch_rx as receive
    return receive(grid, cfg)


def pusch_tx_offline(tb, cfg):
    """生成单层或双层 QPSK 离线上行测试信号。"""
    from .dl import pusch_tx_offline as transmit
    return transmit(tb, cfg)


def pdsch_rx_offline(grid, cfg):
    """接收单层或双层 QPSK 离线下行测试信号。"""
    if isinstance(cfg, dict) and cfg.get('nof_layers') == 2 and 'nof_ports' in cfg:
        from ._mimo_rx import receive
        return receive(grid, cfg, noise_floor=1e-6)
    from .ul import pdsch_rx_offline as receive
    return receive(grid, cfg)
