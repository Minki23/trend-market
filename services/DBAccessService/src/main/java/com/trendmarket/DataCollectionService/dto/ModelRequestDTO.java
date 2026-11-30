package com.trendmarket.DataCollectionService.dto;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.List;
import java.util.Map;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
@JsonInclude(JsonInclude.Include.NON_NULL)
public class ModelRequestDTO {

    @JsonProperty("request_id")
    private String requestId;

    @JsonProperty("stock_id")
    private Long stockId;

    @JsonProperty("stock_ids")
    private List<Long> stockIds;

    private String ticker;

    private List<String> tickers;

    private String model;

    private List<String> models;

    private Integer horizon;

    private List<Integer> horizons;

    private List<Double> thresholds;

    private Map<Integer, String> labels;

    @JsonProperty("include_metrics")
    private Boolean includeMetrics;

    @JsonProperty("max_stocks")
    private Integer maxStocks;

    @JsonProperty("xtb_only")
    private Boolean xtbOnly;

    private Boolean persist;

    private Boolean tune;

    @JsonProperty("reuse_parquet")
    private Boolean reuseParquet;

    @JsonProperty("include_classification_models")
    private Boolean includeClassificationModels;

    @JsonProperty("default_model")
    private String defaultModel;

    @JsonProperty("dataset_source")
    private String datasetSource;

    @JsonProperty("start_date")
    private String startDate;

    @JsonProperty("end_date")
    private String endDate;

    @JsonProperty("train_start")
    private String trainStart;

    @JsonProperty("train_end")
    private String trainEnd;

    @JsonProperty("val_start")
    private String valStart;

    @JsonProperty("val_end")
    private String valEnd;

    @JsonProperty("test_start")
    private String testStart;

    @JsonProperty("test_end")
    private String testEnd;

    @JsonProperty("training_years")
    private Integer trainingYears;

    // Diversified Capital Allocation Parameters
    private Double budget;

    @JsonProperty("top_k")
    private Integer topK;

    @JsonProperty("max_allocation_pct")
    private Double maxAllocationPct;

    @JsonProperty("allocation_mode")
    private String allocationMode;

    @JsonProperty("ranking_horizon")
    private String rankingHorizon;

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
}
