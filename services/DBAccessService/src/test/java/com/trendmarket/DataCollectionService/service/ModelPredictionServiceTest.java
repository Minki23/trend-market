package com.trendmarket.DataCollectionService.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.trendmarket.DataCollectionService.data.Stock;
import com.trendmarket.DataCollectionService.dto.ModelRequestDTO;
import com.trendmarket.DataCollectionService.mqtt.MqttTopics;
import com.trendmarket.DataCollectionService.repository.StockRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.messaging.Message;
import org.springframework.messaging.MessageChannel;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

class ModelPredictionServiceTest {

    private ObjectMapper objectMapper;
    private StockRepository stockRepository;
    private MessageChannel mqttOutboundChannel;
    private ModelPredictionService service;

    @BeforeEach
    void setUp() {
        objectMapper = new ObjectMapper();
        stockRepository = mock(StockRepository.class);
        mqttOutboundChannel = mock(MessageChannel.class);
        service = new ModelPredictionService(objectMapper, stockRepository, mqttOutboundChannel);

        Stock sample = new Stock("CDR.WA", "CD Projekt", "Technology", "GPW");
        sample.setStockId(101L);
        when(stockRepository.findByTicker("CDR.WA")).thenReturn(Optional.of(sample));
    }

    @Test
    void predictPublishesToModelPredictTopicAndCorrelatesMqttReply() {
        when(mqttOutboundChannel.send(any())).thenAnswer(invocation -> {
            Message<?> msg = invocation.getArgument(0);
            assertEquals(MqttTopics.MODEL_PREDICT, msg.getHeaders().get(MqttHeaders.TOPIC));
            Map<?, ?> payload = objectMapper.readValue(msg.getPayload().toString(), Map.class);
            String reqId = payload.get("request_id").toString();
            assertEquals(101, ((Number) payload.get("stock_id")).intValue());
            assertEquals("xgboost", payload.get("model"));

            String mockReply = String.format(
                    "{\"request_id\":\"%s\",\"status\":\"ok\",\"action\":\"predict\",\"selected_model\":\"xgboost\"}",
                    reqId
            );
            service.handleResult(mockReply);
            return true;
        });

        ModelRequestDTO req = ModelRequestDTO.builder()
                .ticker("CDR.WA")
                .model("xgboost")
                .horizons(List.of(1, 2))
                .build();

        Map<String, Object> result = service.predict(req, 5);
        assertEquals("ok", result.get("status"));
        assertEquals("predict", result.get("action"));
        assertEquals("xgboost", result.get("selected_model"));
    }

    @Test
    void comparePublishesToModelCompareTopicAndCorrelatesReply() {
        when(mqttOutboundChannel.send(any())).thenAnswer(invocation -> {
            Message<?> msg = invocation.getArgument(0);
            assertEquals(MqttTopics.MODEL_COMPARE, msg.getHeaders().get(MqttHeaders.TOPIC));
            Map<?, ?> payload = objectMapper.readValue(msg.getPayload().toString(), Map.class);
            String reqId = payload.get("request_id").toString();

            String mockReply = String.format(
                    "{\"request_id\":\"%s\",\"status\":\"ok\",\"action\":\"compare\",\"horizons\":[1,2]}",
                    reqId
            );
            service.handleResult(mockReply);
            return true;
        });

        ModelRequestDTO req = ModelRequestDTO.builder()
                .stockId(101L)
                .horizons(List.of(1, 2))
                .thresholds(List.of(-0.05, -0.02, 0.02, 0.05))
                .build();

        Map<String, Object> result = service.compareAllMethods(req, 5);
        assertEquals("ok", result.get("status"));
        assertEquals("compare", result.get("action"));
        assertEquals(result, service.getLatestResult());
    }

    @Test
    void unlimitedTimeoutZeroWaitsForCompletionAndForwardsDiversificationFields() {
        when(mqttOutboundChannel.send(any())).thenAnswer(invocation -> {
            Message<?> msg = invocation.getArgument(0);
            assertEquals(MqttTopics.MODEL_COMPARE, msg.getHeaders().get(MqttHeaders.TOPIC));
            Map<?, ?> payload = objectMapper.readValue(msg.getPayload().toString(), Map.class);
            String reqId = payload.get("request_id").toString();
            assertEquals(15000.0, ((Number) payload.get("budget")).doubleValue());
            assertEquals(5, ((Number) payload.get("top_k")).intValue());
            assertEquals(20.0, ((Number) payload.get("max_allocation_pct")).doubleValue());
            assertEquals("inverse_volatility", payload.get("allocation_mode"));
            assertEquals("combined_1d_2d", payload.get("ranking_horizon"));

            String mockReply = String.format(
                    "{\"request_id\":\"%s\",\"status\":\"ok\",\"action\":\"compare\",\"investment_plan\":{\"budget\":15000.0,\"positions_count\":4}}",
                    reqId
            );
            service.handleResult(mockReply);
            return true;
        });

        ModelRequestDTO req = ModelRequestDTO.builder()
                .horizons(List.of(1, 2))
                .budget(15000.0)
                .topK(5)
                .maxAllocationPct(20.0)
                .allocationMode("inverse_volatility")
                .rankingHorizon("combined_1d_2d")
                .roundWholeShares(true)
                .filterUnprofitableAfterFees(true)
                .build();

        Map<String, Object> result = service.compareAllMethods(req, 0);
        assertEquals("ok", result.get("status"));
        assertNotNull(result.get("investment_plan"));
    }
}
