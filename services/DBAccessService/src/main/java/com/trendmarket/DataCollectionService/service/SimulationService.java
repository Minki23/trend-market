package com.trendmarket.DataCollectionService.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.trendmarket.DataCollectionService.data.Stock;
import com.trendmarket.DataCollectionService.dto.SimulationRequestDTO;
import com.trendmarket.DataCollectionService.mqtt.MqttTopics;
import com.trendmarket.DataCollectionService.repository.StockRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.integration.support.MessageBuilder;
import org.springframework.messaging.MessageChannel;
import org.springframework.stereotype.Service;

import java.time.Instant;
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
public class SimulationService {

    private static final Logger logger = LoggerFactory.getLogger(SimulationService.class);

    private final ObjectMapper objectMapper;
    private final StockRepository stockRepository;
    private final MessageChannel mqttOutboundChannel;
    private final ModelPredictionService modelPredictionService;
    private final ConcurrentHashMap<String, CompletableFuture<Map<String, Object>>> pendingRequests =
            new ConcurrentHashMap<>();
    private volatile Map<String, Object> latestSimulationResult = new LinkedHashMap<>();

    public SimulationService(
            ObjectMapper objectMapper,
            StockRepository stockRepository,
            @Qualifier("mqttOutboundChannel") MessageChannel mqttOutboundChannel,
            ModelPredictionService modelPredictionService
    ) {
        this.objectMapper = objectMapper;
        this.stockRepository = stockRepository;
        this.mqttOutboundChannel = mqttOutboundChannel;
        this.modelPredictionService = modelPredictionService;
    }

    public Map<String, Object> runSimulation(SimulationRequestDTO request, long timeoutSeconds) {
        SimulationRequestDTO prepared = prepareRequest(request);
        return sendAndAwait(MqttTopics.SIMULATION_RUN, prepared, timeoutSeconds);
    }

    public Map<String, Object> compareAllMethodsSimulation(SimulationRequestDTO request, long timeoutSeconds) {
        SimulationRequestDTO prepared = prepareRequest(request);
        return sendAndAwait(MqttTopics.SIMULATION_COMPARE, prepared, timeoutSeconds);
    }

    public Map<String, Object> getOrUpdateConfig(SimulationRequestDTO request, long timeoutSeconds) {
        SimulationRequestDTO prepared = prepareRequest(request);
        return sendAndAwait(MqttTopics.SIMULATION_CONFIG, prepared, timeoutSeconds);
    }

    public Map<String, Object> getLatestSimulationResult() {
        return latestSimulationResult;
    }

    public void handleProgress(String payload) {
        modelPredictionService.handleProgress(payload);
        try {
            Map<String, Object> prog = objectMapper.readValue(
                    payload,
                    new TypeReference<Map<String, Object>>() {}
            );
            Object partialObj = prog.get("partial_simulation");
            if (partialObj instanceof Map<?, ?>) {
                @SuppressWarnings("unchecked")
                Map<String, Object> partialMap = (Map<String, Object>) partialObj;
                latestSimulationResult = partialMap;
            }
        } catch (Exception ignored) {
        }
    }

    public void handleResult(String payload) {
        try {
            Map<String, Object> result = objectMapper.readValue(
                    payload,
                    new TypeReference<Map<String, Object>>() {}
            );
            latestSimulationResult = result;
            Object reqIdObj = result.get("request_id");
            String requestId = reqIdObj != null ? reqIdObj.toString() : null;
            String status = result.get("status") != null ? result.get("status").toString() : "ok";
            Object elapsed = result.get("elapsed_sec");
            modelPredictionService.recordActivityLog(
                    "ok".equalsIgnoreCase(status) ? "SUCCESS" : "ERROR",
                    "SimulationService",
                    "ok".equalsIgnoreCase(status)
                            ? String.format("Completed simulation (id=%s, elapsed=%ss)", requestId, elapsed)
                            : String.format("Simulation error: %s", result.get("error")),
                    requestId,
                    100
            );

            if (requestId != null) {
                CompletableFuture<Map<String, Object>> future = pendingRequests.remove(requestId);
                if (future != null) {
                    future.complete(result);
                }
            }
        } catch (Exception e) {
            logger.error("Failed to parse SimulationService result from MQTT: {}", e.getMessage(), e);
        }
    }

    private SimulationRequestDTO prepareRequest(SimulationRequestDTO incoming) {
        SimulationRequestDTO req = incoming != null ? incoming : new SimulationRequestDTO();
        ensureRequestId(req);

        if (req.getStockId() == null && req.getTicker() != null && !req.getTicker().isBlank()) {
            String ticker = req.getTicker().trim();
            Stock stock = stockRepository.findByTicker(ticker)
                    .orElseThrow(() -> new IllegalArgumentException("Stock not found for ticker: " + ticker));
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

    private String ensureRequestId(SimulationRequestDTO req) {
        if (req.getRequestId() == null || req.getRequestId().isBlank()) {
            req.setRequestId("sim-" + UUID.randomUUID().toString().substring(0, 8));
        }
        return req.getRequestId();
    }

    private void publishToMqtt(String topic, SimulationRequestDTO request) {
        try {
            String payload = objectMapper.writeValueAsString(request);
            mqttOutboundChannel.send(
                    MessageBuilder.withPayload(payload)
                            .setHeader(MqttHeaders.TOPIC, topic)
                            .build()
            );
        } catch (Exception e) {
            throw new IllegalStateException("Failed to publish MQTT simulation message to topic " + topic, e);
        }
    }

    private Map<String, Object> sendAndAwait(String topic, SimulationRequestDTO request, long timeoutSeconds) {
        String requestId = ensureRequestId(request);
        CompletableFuture<Map<String, Object>> future = new CompletableFuture<>();
        pendingRequests.put(requestId, future);

        try {
            publishToMqtt(topic, request);
            if (timeoutSeconds <= 0) {
                return future.get();
            }
            return future.get(timeoutSeconds, TimeUnit.SECONDS);
        } catch (TimeoutException e) {
            pendingRequests.remove(requestId, future);
            Map<String, Object> timeoutResp = new LinkedHashMap<>();
            timeoutResp.put("request_id", requestId);
            timeoutResp.put("status", "timeout");
            timeoutResp.put("topic", topic);
            timeoutResp.put("timestamp", Instant.now().toString());
            timeoutResp.put("message", "Timed out waiting for SimulationService response on " + MqttTopics.SIMULATION_RESULT);
            return timeoutResp;
        } catch (InterruptedException e) {
            pendingRequests.remove(requestId, future);
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Interrupted while waiting for SimulationService response", e);
        } catch (ExecutionException e) {
            pendingRequests.remove(requestId, future);
            throw new IllegalStateException("SimulationService request failed", e.getCause());
        } catch (RuntimeException e) {
            pendingRequests.remove(requestId, future);
            throw e;
        }
    }
}
