package com.trendmarket.DataCollectionService.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@JsonInclude(JsonInclude.Include.NON_NULL)
public class SimulationRequestDTO {

    @JsonProperty("request_id")
    private String requestId;

    private String action;

    @JsonProperty("stock_id")
    private Long stockId;

    @JsonProperty("stock_ids")
    private List<Long> stockIds;

    private String ticker;

    private List<String> tickers;

    @JsonProperty("max_stocks")
    private Integer maxStocks;

    @JsonProperty("xtb_only")
    private Boolean xtbOnly;

    private String model;

    private List<String> models;

    private Integer horizon;

    private List<Integer> horizons;

    @JsonProperty("initial_capital")
    private Double initialCapital;

    @JsonProperty("simulation_mode")
    private String simulationMode;

    @JsonProperty("allocation_mode")
    private String allocationMode;

    @JsonProperty("max_allocation_pct")
    private Double maxAllocationPct;

    @JsonProperty("ranking_horizon")
    private String rankingHorizon;

    @JsonProperty("round_whole_shares")
    private Boolean roundWholeShares;

    @JsonProperty("filter_unprofitable_after_fees")
    private Boolean filterUnprofitableAfterFees;

    @JsonProperty("allow_short")
    private Boolean allowShort;

    @JsonProperty("top_k")
    private Integer topK;

    @JsonProperty("simulation_days")
    private Integer simulationDays;

    @JsonProperty("sim_start_date")
    private String simStartDate;

    @JsonProperty("sim_end_date")
    private String simEndDate;

    @JsonProperty("min_predicted_return_pct")
    private Double minPredictedReturnPct;

    @JsonProperty("min_predicted_category")
    private Integer minPredictedCategory;

    @JsonProperty("stop_loss_pct")
    private Double stopLossPct;

    @JsonProperty("take_profit_pct")
    private Double takeProfitPct;

    private String preset;

    @JsonProperty("tax_rate_pct")
    private Double taxRatePct;

    @JsonProperty("tax_mode")
    private String taxMode;

    @JsonProperty("commission_pct")
    private Double commissionPct;

    @JsonProperty("min_commission")
    private Double minCommission;

    @JsonProperty("slippage_pct")
    private Double slippagePct;

    @JsonProperty("fx_fee_pct")
    private Double fxFeePct;

    @JsonProperty("fixed_fee_per_trade")
    private Double fixedFeePerTrade;

    private List<Double> thresholds;

    @JsonProperty("reply_topic")
    private String replyTopic;
}
