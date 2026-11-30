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
public class DailyRoutineRequestDTO {

    @JsonProperty("request_id")
    private String requestId;

    @JsonProperty("skip_price_pull")
    private Boolean skipPricePull;

    @JsonProperty("pull_all_stocks")
    private Boolean pullAllStocks;

    @JsonProperty("skip_indicators")
    private Boolean skipIndicators;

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

    private List<Integer> horizons;

    @JsonProperty("ranking_horizon")
    private String rankingHorizon;

    private Double budget;

    @JsonProperty("top_k")
    private Integer topK;

    @JsonProperty("max_allocation_pct")
    private Double maxAllocationPct;

    @JsonProperty("allocation_mode")
    private String allocationMode;

    @JsonProperty("min_predicted_return_pct")
    private Double minPredictedReturnPct;

    @JsonProperty("min_predicted_category")
    private Integer minPredictedCategory;

    @JsonProperty("round_whole_shares")
    private Boolean roundWholeShares;

    @JsonProperty("filter_unprofitable_after_fees")
    private Boolean filterUnprofitableAfterFees;

    private String preset;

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

    @JsonProperty("tax_rate_pct")
    private Double taxRatePct;

    private List<Double> thresholds;
}
