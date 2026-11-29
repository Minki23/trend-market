package com.trendmarket.DataCollectionService.mqtt;

public final class MqttTopics {

    private MqttTopics() {
    }

    public static final String DATABASE = "database";
    public static final String DATA = "data";
    public static final String STOCK = "stock";
    public static final String FETCH = "fetch_stocks";
    public static final String FETCH_PRICES = "fetch_prices";
    public static final String PRICE = "price";
    public static final String PRICE_PULL_COMPLETE = "price/pull-complete";
    public static final String INDICATOR_PRICE_CHECK = "indicator/price-check";
    public static final String INDICATOR_RESULT = "indicator/result";

    public static final String MODEL_PREDICT = "model/predict";
    public static final String MODEL_COMPARE = "model/compare";
    public static final String MODEL_TRAIN = "model/train";
    public static final String MODEL_CONFIG = "model/config";
    public static final String MODEL_RESULT = "model/result";
    public static final String MODEL_PROGRESS = "model/progress";

    public static final String SIMULATION_RUN = "simulation/run";
    public static final String SIMULATION_COMPARE = "simulation/compare";
    public static final String SIMULATION_CONFIG = "simulation/config";
    public static final String SIMULATION_RESULT = "simulation/result";
    public static final String SIMULATION_PROGRESS = "simulation/progress";
}
