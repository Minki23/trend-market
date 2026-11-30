package com.trendmarket.DataCollectionService.service;

import com.fasterxml.jackson.datatype.jsr310.JavaTimeModule;
import com.trendmarket.DataCollectionService.data.Stock;
import com.trendmarket.DataCollectionService.data.StockPrice;
import com.trendmarket.DataCollectionService.dto.PriceDTO;
import com.trendmarket.DataCollectionService.dto.IndicatorPriceDTO;
import com.trendmarket.DataCollectionService.repository.PriceRepository;
import com.trendmarket.DataCollectionService.repository.StockRepository;
import org.springframework.integration.support.MessageBuilder;
import org.springframework.integration.mqtt.support.MqttHeaders;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.beans.factory.annotation.Value;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.messaging.MessageChannel;
import org.springframework.messaging.MessageDeliveryException;
import org.springframework.stereotype.Service;
import com.trendmarket.DataCollectionService.mqtt.MqttTopics;
import org.springframework.core.task.TaskExecutor;

import java.time.LocalDateTime;
import java.util.*;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;
import java.util.stream.Collectors;

@Service
public class PriceService {

	private final PriceRepository priceRepository;
	private final StockService stockService;
	private final MessageChannel mqttOutboundChannel;
	private final ObjectMapper objectMapper;
	private final StockRepository stockRepository;
	private final Logger logger = Logger.getLogger(PriceService.class.getName());
	private final Map<String, Stock> alreadyFound = new HashMap<>();
	private final TaskExecutor indicatorTaskExecutor;
	private final TechnicalIndicatorService technicalIndicatorService;
	private final int indicatorBatchSize;
	private final java.util.concurrent.atomic.AtomicBoolean indicatorCalculationRunning =
			new java.util.concurrent.atomic.AtomicBoolean();
	private final java.util.concurrent.ConcurrentHashMap<String, java.util.concurrent.CompletableFuture<Map<String, Object>>> pendingPricePulls =
			new java.util.concurrent.ConcurrentHashMap<>();
	private volatile java.util.concurrent.CompletableFuture<Map<String, Object>> latestPricePullFuture = null;

	public PriceService(StockService stockService, PriceRepository priceRepository,
			@Qualifier("mqttOutboundChannel") MessageChannel mqttOutboundChannel, StockRepository stockRepository,
			@Qualifier("indicatorTaskExecutor") TaskExecutor indicatorTaskExecutor,
			TechnicalIndicatorService technicalIndicatorService,
			@Value("${INDICATOR_BATCH_SIZE:1}") int indicatorBatchSize) {
		this.priceRepository = priceRepository;
		this.stockService = stockService;
		this.mqttOutboundChannel = mqttOutboundChannel;
		this.objectMapper = new ObjectMapper();
		objectMapper.registerModule(new JavaTimeModule());
		this.stockRepository = stockRepository;
		this.indicatorTaskExecutor = indicatorTaskExecutor;
		this.technicalIndicatorService = technicalIndicatorService;
		if (indicatorBatchSize <= 0) {
			throw new IllegalArgumentException("INDICATOR_BATCH_SIZE must be greater than zero");
		}
		this.indicatorBatchSize = indicatorBatchSize;
	}

	public void pullPricesFromAPI() {
		Map<String, String> stockNames = stockService.getAllNamesFromDatabase();
		sendPriceFetchRequest(stockNames.keySet(), null);
	}

	public void pullPricesForStocksWithPrices() {
		sendPriceFetchRequest(new LinkedHashSet<>(priceRepository.findDistinctTickers()), null);
	}

	public Map<String, Object> pullPricesAndAwait(boolean pullAllStocks, long timeoutSeconds) {
		Collection<String> tickers = pullAllStocks
				? stockService.getAllNamesFromDatabase().keySet()
				: new LinkedHashSet<>(priceRepository.findDistinctTickers());
		if (tickers.isEmpty()) {
			tickers = stockService.getAllNamesFromDatabase().keySet();
		}
		String requestId = "pull-" + UUID.randomUUID().toString().substring(0, 8);
		java.util.concurrent.CompletableFuture<Map<String, Object>> future = new java.util.concurrent.CompletableFuture<>();
		pendingPricePulls.put(requestId, future);
		latestPricePullFuture = future;
		try {
			sendPriceFetchRequest(tickers, requestId);
			if (timeoutSeconds <= 0) {
				return future.get();
			}
			return future.get(timeoutSeconds, java.util.concurrent.TimeUnit.SECONDS);
		} catch (java.util.concurrent.TimeoutException e) {
			pendingPricePulls.remove(requestId, future);
			Map<String, Object> timeoutMap = new LinkedHashMap<>();
			timeoutMap.put("request_id", requestId);
			timeoutMap.put("status", "timeout");
			timeoutMap.put("total", tickers.size());
			timeoutMap.put("message", "Timed out after " + timeoutSeconds + "s waiting for YfinanceService price/pull-complete");
			return timeoutMap;
		} catch (InterruptedException e) {
			pendingPricePulls.remove(requestId, future);
			Thread.currentThread().interrupt();
			throw new IllegalStateException("Interrupted while waiting for price pull completion", e);
		} catch (java.util.concurrent.ExecutionException e) {
			pendingPricePulls.remove(requestId, future);
			throw new IllegalStateException("Price pull failed", e.getCause());
		}
	}

	public void handlePricePullComplete(String payload) {
		try {
			Map<String, Object> event = objectMapper.readValue(
					payload,
					new com.fasterxml.jackson.core.type.TypeReference<Map<String, Object>>() {}
			);
			Object reqIdObj = event.get("request_id");
			String reqId = reqIdObj != null ? reqIdObj.toString().trim() : null;
			logger.info(String.format("Received price/pull-complete event: request_id=%s, sent=%s, skipped=%s, failed=%s",
					reqId, event.get("sent"), event.get("skipped"), event.get("failed")));
			if (reqId != null && !reqId.isEmpty()) {
				java.util.concurrent.CompletableFuture<Map<String, Object>> future = pendingPricePulls.remove(reqId);
				if (future != null) {
					future.complete(event);
					return;
				}
			}
			java.util.concurrent.CompletableFuture<Map<String, Object>> fallback = latestPricePullFuture;
			if (fallback != null && !fallback.isDone()) {
				fallback.complete(event);
			}
		} catch (Exception e) {
			logger.log(Level.WARNING, "Failed to parse price/pull-complete payload: " + e.getMessage(), e);
		}
	}

	public List<String> getTickersWithPrices() {
		return priceRepository.findDistinctTickers();
	}

	public Map<String, String> getLatestPriceDatesPerTicker() {
		Map<String, String> latestByTicker = new LinkedHashMap<>();
		for (Object[] row : priceRepository.findLatestDateTimePerTicker()) {
			if (row != null && row.length >= 2 && row[0] != null && row[1] != null) {
				String ticker = row[0].toString().trim();
				LocalDateTime maxDt = (LocalDateTime) row[1];
				latestByTicker.put(ticker, maxDt.toLocalDate().toString());
			}
		}
		return latestByTicker;
	}

	private void sendPriceFetchRequest(Collection<String> tickers, String requestId) {
		String payload;
		try {
			Map<String, String> dbLatestDates = getLatestPriceDatesPerTicker();
			Map<String, String> tickerToLatestDate = new LinkedHashMap<>();
			for (String ticker : tickers) {
				if (ticker == null || ticker.isBlank()) {
					continue;
				}
				String clean = ticker.trim();
				tickerToLatestDate.put(clean, dbLatestDates.get(clean));
			}
			if (requestId != null && !requestId.isBlank()) {
				Map<String, Object> envelope = new LinkedHashMap<>();
				envelope.put("request_id", requestId);
				envelope.put("tickers", tickerToLatestDate);
				payload = objectMapper.writeValueAsString(envelope);
			} else {
				payload = objectMapper.writeValueAsString(tickerToLatestDate);
			}
		} catch (Exception e) {
			throw new IllegalStateException("Couldn't serialize price fetch tickers", e);
		}
		logger.info(String.format("Dispatched incremental price pull for %d tickers (requestId=%s)",
				tickers.size(), requestId != null ? requestId : "none"));
		mqttOutboundChannel
				.send(MessageBuilder.withPayload(payload).setHeader(MqttHeaders.TOPIC, "fetch_prices").build());
	}

	public boolean startIndicatorCheck() {
		if (!indicatorCalculationRunning.compareAndSet(false, true)) {
			return false;
		}
		try {
			indicatorTaskExecutor.execute(this::requestIndicatorCheck);
			return true;
		} catch (RuntimeException exception) {
			indicatorCalculationRunning.set(false);
			throw exception;
		}
	}

	public Map<String, Object> runIndicatorCheckSync() {
		long waitStart = System.nanoTime();
		while (!indicatorCalculationRunning.compareAndSet(false, true)) {
			try {
				Thread.sleep(250);
			} catch (InterruptedException e) {
				Thread.currentThread().interrupt();
				throw new IllegalStateException("Interrupted waiting for indicator lock", e);
			}
			if (elapsedMillis(waitStart) > 300_000) {
				Map<String, Object> busy = new LinkedHashMap<>();
				busy.put("status", "already_running");
				busy.put("message", "Indicator calculation was already running and did not finish within timeout");
				return busy;
			}
		}
		return executeIndicatorCheckInternal();
	}

	private void requestIndicatorCheck() {
		executeIndicatorCheckInternal();
	}

	private Map<String, Object> executeIndicatorCheckInternal() {
		long requestStartedAt = System.nanoTime();
		logger.info("Indicator calculation started");
		int tickerCount = 0;
		int skippedTickers = 0;
		int recordCount = 0;
		Map<String, PendingIndicatorBatch> pendingBatches = new LinkedHashMap<>();
		try {
			Map<String, LocalDateTime> latestPriceDtMap = new LinkedHashMap<>();
			List<Object[]> priceMaxRows = priceRepository.findLatestDateTimePerTicker();
			if (priceMaxRows != null) {
				for (Object[] row : priceMaxRows) {
					if (row != null && row.length >= 2 && row[0] != null && row[1] != null) {
						latestPriceDtMap.put(row[0].toString().trim(), (LocalDateTime) row[1]);
					}
				}
			}
			Map<String, LocalDateTime> latestIndDtMap = technicalIndicatorService.getLatestIndicatorDatetimesPerTicker();
			List<String> tickers = !latestPriceDtMap.isEmpty()
					? new ArrayList<>(latestPriceDtMap.keySet())
					: priceRepository.findDistinctTickers();
			logger.info(String.format("Indicator ticker batches found: count=%d, batchSize=%d",
					tickers.size(), indicatorBatchSize));
			for (String ticker : tickers) {
				long tickerStartedAt = System.nanoTime();
				try {
					LocalDateTime maxPriceDt = latestPriceDtMap.get(ticker);
					LocalDateTime latestIndicatorDatetime = latestIndDtMap.containsKey(ticker)
							? latestIndDtMap.get(ticker)
							: technicalIndicatorService.getLatestIndicatorDatetime(ticker);
					if (maxPriceDt != null && latestIndicatorDatetime != null && !maxPriceDt.isAfter(latestIndicatorDatetime)) {
						skippedTickers++;
						continue;
					}
					logger.info(String.format("Loading indicator batch: ticker=%s", ticker));
					List<StockPrice> allStockPrices = priceRepository.findByStock_TickerOrderByDateTimeAsc(ticker);
					logger.info(String.format("Indicator batch loaded: ticker=%s, records=%d",
							ticker, allStockPrices.size()));
					int existingRecordCount = 0;
					int newRecordCount = allStockPrices.size();
					if (latestIndicatorDatetime != null) {
						existingRecordCount = (int) allStockPrices.stream()
								.filter(price -> !price.getDateTime().isAfter(latestIndicatorDatetime))
								.count();
						newRecordCount = (int) allStockPrices.stream()
								.filter(price -> price.getDateTime().isAfter(latestIndicatorDatetime))
								.count();
					}
					logger.info(String.format(
							"Indicator records checked: ticker=%s, latestIndicatorDatetime=%s, existing=%d, new=%d",
							ticker, latestIndicatorDatetime, existingRecordCount, newRecordCount));
					if (newRecordCount <= 0) {
						skippedTickers++;
						logger.info(String.format("Indicator batch skipped: ticker=%s, no new records", ticker));
						continue;
					}
					// Send full price history so rolling indicators (SMA20, EMA26, MACD, RSI14, Bollinger, ATR14, OBV)
					// have complete warm-up context; TechnicalIndicatorService only persists rows > latestIndicatorDatetime.
					List<IndicatorPriceDTO> prices = allStockPrices.stream()
							.map(price -> new IndicatorPriceDTO(
									ticker,
									price.getDateTime(),
									price.getTimestamp(),
									price.getOpen(),
									price.getHigh(),
									price.getLow(),
									price.getClose(),
									price.getVolume()
							))
							.toList();
					String payload = objectMapper.writeValueAsString(prices);
					java.util.concurrent.CompletableFuture<Integer> resultFuture =
							technicalIndicatorService.registerBatch(ticker, latestIndicatorDatetime);
					logger.info(String.format("Sending indicator batch: ticker=%s, fullRecords=%d, newRecords=%d, payloadBytes=%d",
							ticker, prices.size(), newRecordCount, payload.getBytes(java.nio.charset.StandardCharsets.UTF_8).length));
					try {
						mqttOutboundChannel.send(MessageBuilder.withPayload(payload)
								.setHeader(MqttHeaders.TOPIC, MqttTopics.INDICATOR_PRICE_CHECK)
								.build());
						pendingBatches.put(
								ticker,
								new PendingIndicatorBatch(resultFuture, tickerStartedAt, newRecordCount)
						);
						logger.info(String.format("Indicator batch sent: ticker=%s, pending=%d/%d",
								ticker, pendingBatches.size(), indicatorBatchSize));
					} catch (Exception exception) {
						technicalIndicatorService.cancelBatch(ticker, resultFuture);
						throw exception;
					}
					if (pendingBatches.size() >= indicatorBatchSize) {
						int[] persisted = awaitPendingBatches(pendingBatches);
						tickerCount += persisted[0];
						recordCount += persisted[1];
					}
				} catch (Exception tickerException) {
					logger.log(Level.SEVERE, String.format("Indicator batch failed: ticker=%s", ticker),
							tickerException);
				}
			}
			int[] persisted = awaitPendingBatches(pendingBatches);
			tickerCount += persisted[0];
			recordCount += persisted[1];
			long totalMs = elapsedMillis(requestStartedAt);
			logger.info(String.format(
				"Indicator requests completed: tickersUpdated=%d, tickersSkipped=%d, newRecordsPersisted=%d, totalMs=%d",
				tickerCount, skippedTickers, recordCount, totalMs));
			Map<String, Object> summary = new LinkedHashMap<>();
			summary.put("status", "completed");
			summary.put("tickers_updated", tickerCount);
			summary.put("tickers_skipped", skippedTickers);
			summary.put("records_persisted", recordCount);
			summary.put("elapsed_ms", totalMs);
			return summary;
		} catch (Exception exception) {
			logger.log(java.util.logging.Level.SEVERE, "Indicator calculation request failed", exception);
			Map<String, Object> err = new LinkedHashMap<>();
			err.put("status", "error");
			err.put("error", exception.getMessage());
			err.put("elapsed_ms", elapsedMillis(requestStartedAt));
			return err;
		} finally {
			indicatorCalculationRunning.set(false);
		}
	}

	private int[] awaitPendingBatches(Map<String, PendingIndicatorBatch> pendingBatches) {
		int tickerCount = 0;
		int recordCount = 0;
		for (Map.Entry<String, PendingIndicatorBatch> entry : pendingBatches.entrySet()) {
			String ticker = entry.getKey();
			PendingIndicatorBatch pending = entry.getValue();
			try {
				int persistedRecords = technicalIndicatorService.awaitBatch(ticker, pending.future());
				logger.info(String.format(
						"Indicator batch persisted: ticker=%s, records=%d, batchMs=%d",
						ticker, persistedRecords, elapsedMillis(pending.startedAt())));
				tickerCount++;
				recordCount += pending.recordCount();
			} catch (Exception exception) {
				logger.log(Level.SEVERE, String.format("Indicator batch failed: ticker=%s", ticker),
						exception);
			}
		}
		pendingBatches.clear();
		return new int[] {tickerCount, recordCount};
	}

	private record PendingIndicatorBatch(
			java.util.concurrent.CompletableFuture<Integer> future,
			long startedAt,
			int recordCount
	) {}

	private long elapsedMillis(long startedAt) {
		return (System.nanoTime() - startedAt) / 1_000_000;
	}

	public StockPrice preparePriceDTO(PriceDTO dto) {
		Stock stock;

		LocalDateTime priceDateTime = dto.getDatetime();

		// If datetime is missing, fall back to timestamp (producer may send either)
		if (priceDateTime == null) {
			priceDateTime = dto.getTimestamp();
			if (priceDateTime == null) {
				throw new RuntimeException("Missing required datetime value");
			}
		}

		int dayOfTheWeek = priceDateTime.getDayOfWeek().getValue();

		if (alreadyFound.containsKey(dto.getTicker())) {
			stock = alreadyFound.get(dto.getTicker());
			return dtoToPrice(dto, stock, priceDateTime, dayOfTheWeek);
		}

		if (dto.getTicker() != null && !dto.getTicker().isBlank()) {
			stock = stockRepository.findByTicker(dto.getTicker())
					.orElseThrow(() -> new RuntimeException("Stock not found by ticker: " + dto.getTicker()));
			alreadyFound.put(dto.getTicker(), stock);
		} else {
			throw new RuntimeException("Missing stock identifier: stockId or stock.ticker is required");
		}
		return dtoToPrice(dto, stock, priceDateTime, dayOfTheWeek);
	}

	public void pushPricesToDatabase(List<PriceDTO> pricesDTOList) {
		List<StockPrice> priceList = new ArrayList<>();
		Map<String, LocalDateTime> latestDates = new HashMap<>();
		for (PriceDTO price : pricesDTOList) {
			StockPrice stockPrice = this.preparePriceDTO(price);

			String ticker = stockPrice.getStock().getTicker();

			if (stockPrice.getClose() == null) {
				logger.info(String.format("Record without close value: %s", stockPrice));
				continue;
			}

			LocalDateTime latestDate = latestDates.computeIfAbsent(ticker, t -> {
				final LocalDateTime DEFAULT_DATE = LocalDateTime.of(1900, 1, 1, 0, 0);
				LocalDateTime lastDate = priceRepository.findTopByStockOrderByDateTimeDesc(stockPrice.getStock())
						.map(StockPrice::getDateTime).orElse(DEFAULT_DATE);
				if (lastDate.equals(DEFAULT_DATE))
					logger.info("No previous records found");
				else
					logger.info(String.format("Latest current record for: %s is: %s", ticker, lastDate));
				return lastDate;
			});

			if (!stockPrice.getDateTime().isAfter(latestDate)) {
				continue;
			}

			priceList.add(stockPrice);
		}
		try {
			priceRepository.saveAllAndFlush(priceList);
			Map<String, List<Stock>> tickers = priceList.stream().map(StockPrice::getStock)
					.collect(Collectors.groupingBy(Stock::getTicker));
			if (tickers.isEmpty()) {
				logger.info("All of the records already exists");
			} else {
				logger.info(String.format("Saved %d records for %s", priceList.size(), tickers.keySet()));
			}
		} catch (Exception e) {
			// Batch insert failed; attempt per-record insert to isolate bad rows
			logger.log(Level.WARNING, "Batch insert failed: {0}. Falling back to per-record inserts.", e.getMessage());
			int saved = 0;
			for (StockPrice single : priceList) {
				try {
					// Defensive: ensure timestamp is set
					if (single.getTimestamp() == null) {
						single.setTimestamp(single.getDateTime());
					}
					priceRepository.saveAndFlush(single);
					saved++;
				} catch (Exception ex) {
					String ticker = "<unknown>";
					try {
						ticker = single.getStock().getTicker();
					} catch (Exception ignored) {
					}
					logger.log(Level.SEVERE, String.format("Failed to insert record for %s at %s: %s", ticker,
							single.getDateTime(), ex.getMessage()));
					// continue with next record
				}
			}
			logger.log(Level.INFO,
					String.format("Per-record insert complete: %d saved, %d failed", saved, priceList.size() - saved));
		}
	}

	public StockPrice dtoToPrice(PriceDTO dto, Stock stock, LocalDateTime priceDateTime, int dayOfTheWeek) {

		LocalDateTime timestampVal = dto.getTimestamp() != null ? dto.getTimestamp() : priceDateTime;

		return StockPrice.builder().stock(stock).dateTime(priceDateTime).timestamp(timestampVal)
				.dayOfTheWeek(dayOfTheWeek).open(dto.getOpen()).high(dto.getHigh()).low(dto.getLow())
				.close(dto.getClose()).volume(dto.getVolume()).adjustedClose(dto.getAdjustedClose()).build();
	}

	public Optional<List<StockPrice>> fetchPricesById(Long stockId) {
		return priceRepository.findByStock_StockId(stockId);
	}

	public void clearPricesTable() {
		priceRepository.deleteAllInBatch();
	}

	public List<StockPrice> fetchAllPricesFromDatabase() {
		return priceRepository.findAll();
	}
}
