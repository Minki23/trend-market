from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

from src.config.settings import DEFAULT_TAX_PRESETS


@dataclass
class DeductionConfig:
    """Encapsulates all taxes, broker commissions, spread/slippage, FX fees, and fixed per-trade deductions."""

    preset: str = "gpw_standard"
    tax_rate_pct: float = 19.0  # e.g. 19.0 for 19% Polish Belka capital gains tax
    tax_mode: str = "loss_offset"  # 'loss_offset' (cumulative tax shield), 'per_trade', or 'end_of_simulation'
    commission_pct: float = 0.19  # e.g. 0.19 for 0.19% broker fee on BUY and SELL order value
    min_commission: float = 3.0  # minimum fee per order leg (BUY or SELL) when commission_pct > 0 or min_commission > 0
    slippage_pct: float = 0.05  # e.g. 0.05 for 0.05% adverse execution slippage on entry & exit
    fx_fee_pct: float = 0.0  # e.g. 0.50 for 0.50% currency conversion fee per leg
    fixed_fee_per_trade: float = 0.0  # flat deduction per completed round-trip trade

    @classmethod
    def from_request(cls, req: Dict[str, Any], presets: Optional[Dict[str, Dict[str, Any]]] = None) -> "DeductionConfig":
        avail_presets = presets or DEFAULT_TAX_PRESETS
        preset_key = str(req.get("preset") or "gpw_standard").lower().strip()
        base = dict(avail_presets.get(preset_key, avail_presets.get("gpw_standard", {})))

        def _num(key: str, default_val: float) -> float:
            val = req.get(key)
            if val is not None and str(val).strip() != "":
                return max(0.0, float(val))
            return float(base.get(key, default_val))

        tax_mode = str(req.get("tax_mode") or base.get("tax_mode") or "loss_offset").lower().strip()
        if tax_mode not in ("loss_offset", "per_trade", "end_of_simulation"):
            tax_mode = "loss_offset"

        return cls(
            preset=preset_key,
            tax_rate_pct=_num("tax_rate_pct", 19.0),
            tax_mode=tax_mode,
            commission_pct=_num("commission_pct", 0.19),
            min_commission=_num("min_commission", 3.0),
            slippage_pct=_num("slippage_pct", 0.05),
            fx_fee_pct=_num("fx_fee_pct", 0.0),
            fixed_fee_per_trade=_num("fixed_fee_per_trade", 0.0),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "preset": self.preset,
            "tax_rate_pct": round(self.tax_rate_pct, 4),
            "tax_mode": self.tax_mode,
            "commission_pct": round(self.commission_pct, 4),
            "min_commission": round(self.min_commission, 4),
            "slippage_pct": round(self.slippage_pct, 4),
            "fx_fee_pct": round(self.fx_fee_pct, 4),
            "fixed_fee_per_trade": round(self.fixed_fee_per_trade, 4),
        }


@dataclass
class TradeExecutionBreakdown:
    """Detailed accounting breakdown for a single executed round-trip trade."""

    allocated_capital: float
    entry_raw_price: float
    exit_raw_price: float
    entry_effective_price: float
    exit_effective_price: float
    shares: float
    gross_entry_value: float
    gross_exit_value: float
    gross_pnl: float
    gross_return_pct: float
    entry_commission: float
    exit_commission: float
    total_commission: float
    entry_slippage_cost: float
    exit_slippage_cost: float
    total_slippage_cost: float
    entry_fx_cost: float
    exit_fx_cost: float
    total_fx_cost: float
    fixed_fee_cost: float
    pre_tax_net_pnl: float
    tax_paid: float
    net_pnl: float
    net_return_pct: float


class TaxAndFeeLedger:
    """Stateful tax and broker deduction ledger for a single method's simulation run.
    Tracks cumulative realized taxable profit high-water mark so losses offset gains when tax_mode == 'loss_offset'.
    """

    def __init__(self, config: DeductionConfig) -> None:
        self.config = config
        self.cumulative_taxable_pnl: float = 0.0
        self.taxed_high_water_mark: float = 0.0
        self.total_tax_paid: float = 0.0
        self.total_commissions_paid: float = 0.0
        self.total_slippage_cost: float = 0.0
        self.total_fx_cost: float = 0.0
        self.total_fixed_fees: float = 0.0

    def _compute_order_commission(self, notional: float) -> float:
        if notional <= 0.0:
            return 0.0
        rate = self.config.commission_pct / 100.0
        raw_comm = notional * rate
        if self.config.min_commission > 0.0 and (rate > 0.0 or self.config.min_commission > 0.0):
            # Cap min commission at 10% of order notional so tiny test allocations aren't wiped out
            eff_min = min(self.config.min_commission, notional * 0.10)
            return float(max(raw_comm, eff_min))
        return float(raw_comm)

    def estimate_expected_pre_tax_net_pnl(
        self,
        allocated_capital: float,
        entry_price: float,
        expected_return: float,
        round_whole_shares: bool = False,
        direction: int = 1,
    ) -> Tuple[float, float]:
        """Estimate `(shares, expected_pre_tax_net_pnl)` at `expected_return` before executing a trade
        so trades whose expected gain cannot cover broker commissions & slippage can be filtered out.
        Supports both LONG (`direction >= 0`) and SHORT (`direction < 0`) trades.
        """
        cap = max(0.0, float(allocated_capital))
        p_in = max(1e-8, float(entry_price))
        p_out = max(1e-8, p_in * (1.0 + float(expected_return)))
        slip_rate = self.config.slippage_pct / 100.0
        fx_rate = self.config.fx_fee_pct / 100.0
        half_fixed = self.config.fixed_fee_per_trade / 2.0

        est_entry_comm = self._compute_order_commission(cap)
        est_entry_fx = cap * fx_rate
        avail = max(0.0, cap - est_entry_comm - est_entry_fx - half_fixed)
        if direction >= 0:
            eff_entry_price = p_in * (1.0 + slip_rate)
            eff_exit_price = p_out * (1.0 - slip_rate)
            eff_price_return = (eff_exit_price / max(1e-8, eff_entry_price)) - 1.0
        else:
            eff_entry_price = p_in * (1.0 - slip_rate)
            eff_exit_price = p_out * (1.0 + slip_rate)
            eff_price_return = (eff_entry_price / max(1e-8, eff_exit_price)) - 1.0

        if round_whole_shares:
            shares = float(math.floor(avail / eff_entry_price)) if eff_entry_price > 0 else 0.0
        else:
            shares = avail / eff_entry_price if eff_entry_price > 0 else 0.0

        if shares <= 0.0:
            return 0.0, -self.config.min_commission

        investable_notional = shares * eff_entry_price
        entry_comm = self._compute_order_commission(investable_notional)
        entry_fx = investable_notional * fx_rate
        actual_spent = investable_notional + entry_comm + entry_fx + half_fixed

        position_exit_notional = investable_notional * (1.0 + eff_price_return)
        exit_comm = self._compute_order_commission(position_exit_notional)
        exit_fx = position_exit_notional * fx_rate
        after_fees = max(0.0, position_exit_notional - exit_comm - exit_fx - half_fixed)
        return shares, float(after_fees - actual_spent)

    def execute_round_trip(
        self,
        allocated_capital: float,
        entry_price: float,
        exit_price: float,
        direction: int = 1,
        round_whole_shares: bool = False,
    ) -> TradeExecutionBreakdown:
        """Simulate buying (or shorting if direction == -1) with `allocated_capital` at `entry_price`
        and closing at `exit_price`, deducting commissions, slippage, FX fees, fixed fees, and capital gains tax.
        When `round_whole_shares == True`, floors share count to an integer and only spends the required notional.
        """
        cap = max(0.0, float(allocated_capital))
        p_in = max(1e-8, float(entry_price))
        p_out = max(1e-8, float(exit_price))
        slip_rate = self.config.slippage_pct / 100.0
        fx_rate = self.config.fx_fee_pct / 100.0
        tax_rate = self.config.tax_rate_pct / 100.0

        # 1. Entry costs (commission + FX + half fixed fee)
        entry_comm = self._compute_order_commission(cap)
        entry_fx = cap * fx_rate
        half_fixed = self.config.fixed_fee_per_trade / 2.0
        investable_notional = max(0.0, cap - entry_comm - entry_fx - half_fixed)

        # 2. Entry & exit slippage
        if direction >= 0:
            eff_entry_price = p_in * (1.0 + slip_rate)
            eff_exit_price = p_out * (1.0 - slip_rate)
            raw_return = (p_out / p_in) - 1.0
            eff_price_return = (eff_exit_price / eff_entry_price) - 1.0
        else:
            eff_entry_price = p_in * (1.0 - slip_rate)
            eff_exit_price = p_out * (1.0 + slip_rate)
            raw_return = (p_in / p_out) - 1.0
            eff_price_return = (eff_entry_price / eff_exit_price) - 1.0

        if round_whole_shares:
            shares = float(math.floor(investable_notional / eff_entry_price)) if eff_entry_price > 0 else 0.0
            if shares >= 1.0:
                investable_notional = shares * eff_entry_price
                entry_comm = self._compute_order_commission(investable_notional)
                entry_fx = investable_notional * fx_rate
                cap = investable_notional + entry_comm + entry_fx + half_fixed
            else:
                return TradeExecutionBreakdown(
                    allocated_capital=0.0,
                    entry_raw_price=round(p_in, 4),
                    exit_raw_price=round(p_out, 4),
                    entry_effective_price=round(eff_entry_price, 4),
                    exit_effective_price=round(eff_exit_price, 4),
                    shares=0.0,
                    gross_entry_value=0.0,
                    gross_exit_value=0.0,
                    gross_pnl=0.0,
                    gross_return_pct=round(raw_return, 6),
                    entry_commission=0.0,
                    exit_commission=0.0,
                    total_commission=0.0,
                    entry_slippage_cost=0.0,
                    exit_slippage_cost=0.0,
                    total_slippage_cost=0.0,
                    entry_fx_cost=0.0,
                    exit_fx_cost=0.0,
                    total_fx_cost=0.0,
                    fixed_fee_cost=0.0,
                    pre_tax_net_pnl=0.0,
                    tax_paid=0.0,
                    net_pnl=0.0,
                    net_return_pct=0.0,
                )
        else:
            shares = investable_notional / eff_entry_price if eff_entry_price > 0 else 0.0
        entry_slip_cost = investable_notional * slip_rate

        # Pure gross performance (as if full allocated_capital was invested at raw prices with 0 friction)
        gross_entry_val = cap
        gross_exit_val = cap * (1.0 + raw_return)
        gross_pnl = gross_exit_val - gross_entry_val

        # Actual position value after price move & slippage
        position_exit_notional = investable_notional * (1.0 + eff_price_return)
        exit_slip_cost = (investable_notional * (1.0 + raw_return)) * slip_rate

        # 3. Exit costs
        exit_comm = self._compute_order_commission(position_exit_notional)
        exit_fx = position_exit_notional * fx_rate

        total_comm = entry_comm + exit_comm
        total_slip = entry_slip_cost + exit_slip_cost
        total_fx = entry_fx + exit_fx
        total_fixed = self.config.fixed_fee_per_trade

        # Pre-tax net P&L incorporates price move, slippage, commissions, FX, and fixed fee
        after_fees_capital = max(0.0, position_exit_notional - exit_comm - exit_fx - half_fixed)
        pre_tax_net_pnl = after_fees_capital - cap

        # 4. Capital Gains Tax calculation
        self.cumulative_taxable_pnl += pre_tax_net_pnl
        tax_paid = 0.0

        if tax_rate > 0.0:
            if self.config.tax_mode == "per_trade":
                if pre_tax_net_pnl > 0.0:
                    tax_paid = pre_tax_net_pnl * tax_rate
            elif self.config.tax_mode == "loss_offset":
                # Charge tax only on new cumulative net profit above the previously taxed high-water mark
                if self.cumulative_taxable_pnl > self.taxed_high_water_mark:
                    new_taxable_gain = self.cumulative_taxable_pnl - self.taxed_high_water_mark
                    tax_paid = new_taxable_gain * tax_rate
                    self.taxed_high_water_mark = self.cumulative_taxable_pnl
            elif self.config.tax_mode == "end_of_simulation":
                tax_paid = 0.0

        net_pnl = pre_tax_net_pnl - tax_paid
        net_ret_pct = (net_pnl / cap) if cap > 0 else 0.0

        self.total_tax_paid += tax_paid
        self.total_commissions_paid += total_comm
        self.total_slippage_cost += total_slip
        self.total_fx_cost += total_fx
        self.total_fixed_fees += total_fixed

        return TradeExecutionBreakdown(
            allocated_capital=round(cap, 4),
            entry_raw_price=round(p_in, 4),
            exit_raw_price=round(p_out, 4),
            entry_effective_price=round(eff_entry_price, 4),
            exit_effective_price=round(eff_exit_price, 4),
            shares=round(shares, 6),
            gross_entry_value=round(gross_entry_val, 4),
            gross_exit_value=round(gross_exit_val, 4),
            gross_pnl=round(gross_pnl, 4),
            gross_return_pct=round(raw_return, 6),
            entry_commission=round(entry_comm, 4),
            exit_commission=round(exit_comm, 4),
            total_commission=round(total_comm, 4),
            entry_slippage_cost=round(entry_slip_cost, 4),
            exit_slippage_cost=round(exit_slip_cost, 4),
            total_slippage_cost=round(total_slip, 4),
            entry_fx_cost=round(entry_fx, 4),
            exit_fx_cost=round(exit_fx, 4),
            total_fx_cost=round(total_fx, 4),
            fixed_fee_cost=round(total_fixed, 4),
            pre_tax_net_pnl=round(pre_tax_net_pnl, 4),
            tax_paid=round(tax_paid, 4),
            net_pnl=round(net_pnl, 4),
            net_return_pct=round(net_ret_pct, 6),
        )

    def settle_end_of_simulation_tax(self) -> float:
        """If tax_mode == 'end_of_simulation', compute and record tax on positive total cumulative taxable P&L."""
        tax_rate = self.config.tax_rate_pct / 100.0
        if tax_rate > 0.0 and self.config.tax_mode == "end_of_simulation":
            if self.cumulative_taxable_pnl > 0.0:
                settlement_tax = self.cumulative_taxable_pnl * tax_rate
                self.total_tax_paid += settlement_tax
                self.taxed_high_water_mark = self.cumulative_taxable_pnl
                return round(settlement_tax, 4)
        return 0.0
