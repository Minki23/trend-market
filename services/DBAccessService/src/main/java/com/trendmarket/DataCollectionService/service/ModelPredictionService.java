package com.trendmarket.DataCollectionService.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.trendmarket.DataCollectionService.data.Stock;
import com.trendmarket.DataCollectionService.dto.ModelRequestDTO;
import com.trendmarket.DataCollectionService.mqtt.MqttTopics;
import com.trendmarket.DataCollectionService.repository.StockRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.integration.support.MessageBuilder;
import org.springframework.messaging.MessageChannel;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

@Service
public class ModelPredictionService {

    private static final Logger logger = LoggerFactory.getLogger(ModelPredictionService.class);

    private final ObjectMapper objectMapper;
    private final StockRepository stockRepository;
    private final MessageChannel mqttOutboundChannel;
    private final ConcurrentHashMap<String, CompletableFuture<Map<String, Object>>> pendingRequests =
            new ConcurrentHashMap<>();
    private volatile Map<String, Object> latestResult = new LinkedHashMap<>();

    public ModelPredictionService(
            ObjectMapper objectMapper,
            StockRepository stockRepository,
            @Qualifier("mqttOutboundChannel") MessageChannel mqttOutboundChannel
    ) {
        this.objectMapper = objectMapper;
        this.stockRepository = stockRepository;
        this.mqttOutboundChannel = mqttOutboundChannel;
    }

    public Map<String, Object> predict(ModelRequestDTO request, long timeoutSeconds) {
        return sendAndAwait(MqttTopics.MODEL_PREDICT, prepareRequest(request), timeoutSeconds);
    }

    public Map<String, Object> compareAllMethods(ModelRequestDTO request, long timeoutSeconds) {
        return sendAndAwait(MqttTopics.MODEL_COMPARE, prepareRequest(request), timeoutSeconds);
    }

    public Map<String, Object> updateOrGetConfig(ModelRequestDTO request, long timeoutSeconds) {
        return sendAndAwait(MqttTopics.MODEL_CONFIG, prepareRequest(request), timeoutSeconds);
    }

    public Map<String, Object> triggerTraining(ModelRequestDTO request, boolean waitForCompletion, long timeoutSeconds) {
        ModelRequestDTO prepared = prepareRequest(request);
        if (!waitForCompletion) {
            String requestId = ensureRequestId(prepared);
            publishToMqtt(MqttTopics.MODEL_TRAIN, prepared);
            Map<String, Object> accepted = new LinkedHashMap<>();
            accepted.put("request_id", requestId);
            accepted.put("status", "accepted");
            accepted.put("topic", MqttTopics.MODEL_TRAIN);
            accepted.put("message", "Training request dispatched via MQTT to ModelService");
            return accepted;
        }
        return sendAndAwait(MqttTopics.MODEL_TRAIN, prepared, timeoutSeconds);
    }

    public Map<String, Object> getLatestResult() {
        return latestResult;
    }

    public void handleResult(String payload) {
        try {
            Map<String, Object> result = objectMapper.readValue(
                    payload,
                    new TypeReference<Map<String, Object>>() {}
            );
            latestResult = result;
            Object reqIdObj = result.get("request_id");
            if (reqIdObj != null) {
                String requestId = reqIdObj.toString();
                CompletableFuture<Map<String, Object>> future = pendingRequests.remove(requestId);
                if (future != null) {
                    future.complete(result);
                }
            }
        } catch (Exception e) {
            logger.error("Failed to parse ModelService result from MQTT: {}", e.getMessage(), e);
        }
    }

    private ModelRequestDTO prepareRequest(ModelRequestDTO incoming) {
        ModelRequestDTO req = incoming != null ? incoming : new ModelRequestDTO();
        ensureRequestId(req);

        if (req.getStockId() == null && req.getTicker() != null && !req.getTicker().isBlank()) {
            Stock stock = stockRepository.findByTicker(req.getTicker().trim())
                    .orElseThrow(() -> new IllegalArgumentException("Stock not found for ticker: " + req.getTicker()));
            req.setStockId(stock.getStockId());
        }

        if ((req.getStockIds() == null || req.getStockIds().isEmpty())
                && req.getTickers() != null && !req.getTickers().isEmpty()) {
            List<Long> resolvedIds = new ArrayList<>();
            for (String ticker : req.getTickers()) {
                if (ticker == null || ticker.isBlank()) {
                    continue;
                }
                Stock stock = stockRepository.findByTicker(ticker.trim())
                        .orElseThrow(() -> new IllegalArgumentException("Stock not found for ticker: " + ticker));
                resolvedIds.add(stock.getStockId());
            }
            req.setStockIds(resolvedIds);
        }

        return req;
    }

    private String ensureRequestId(ModelRequestDTO req) {
        if (req.getRequestId() == null || req.getRequestId().isBlank()) {
            req.setRequestId("db-" + UUID.randomUUID().toString().substring(0, 8));
        }
        return req.getRequestId();
    }

    private void publishToMqtt(String topic, ModelRequestDTO request) {
        try {
            String payload = objectMapper.writeValueAsString(request);
            mqttOutboundChannel.send(
                    MessageBuilder.withPayload(payload)
                            .setHeader(MqttHeaders.TOPIC, topic)
                            .build()
            );
        } catch (Exception e) {
            throw new IllegalStateException("Failed to publish MQTT message to topic " + topic, e);
        }
    }

    private Map<String, Object> sendAndAwait(String topic, ModelRequestDTO request, long timeoutSeconds) {
        String requestId = ensureRequestId(request);
        CompletableFuture<Map<String, Object>> future = new CompletableFuture<>();
        pendingRequests.put(requestId, future);

        try {
            publishToMqtt(topic, request);
            return future.get(Math.max(1L, timeoutSeconds), TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            pendingRequests.remove(requestId, future);
            Map<String, Object> timeoutResp = new LinkedHashMap<>();
            timeoutResp.put("request_id", requestId);
            timeoutResp.put("status", "timeout");
            timeoutResp.put("topic", topic);
            timeoutResp.put("message", "Timed out waiting for ModelService response on " + MqttTopics.MODEL_RESULT);
            return timeoutResp;
        } catch (InterruptedException e) {
            pendingRequests.remove(requestId, future);
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for ModelService response", e);
        } catch (ExecutionException e) {
            pendingRequests.remove(requestId, future);
            throw new IllegalStateException("ModelService request failed", e.getCause());
        } catch (RuntimeException e) {
            pendingRequests.remove(requestId, future);
            throw e;
        }
    }
}
