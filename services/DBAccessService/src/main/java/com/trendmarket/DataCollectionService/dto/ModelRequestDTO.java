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
}
