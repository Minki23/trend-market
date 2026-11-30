package com.trendmarket.DataCollectionService.repository;

import com.trendmarket.DataCollectionService.data.Stock;
import com.trendmarket.DataCollectionService.data.TechnicalIndicator;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

import java.time.LocalDateTime;
import java.util.Optional;
import java.util.List;

public interface TechnicalIndicatorRepository extends JpaRepository<TechnicalIndicator, Long> {
    Optional<TechnicalIndicator> findByStockAndDatetime(Stock stock, LocalDateTime datetime);
    List<TechnicalIndicator> findAllByOrderByDatetimeDesc();
    Optional<TechnicalIndicator> findTopByStock_TickerOrderByDatetimeDesc(String ticker);

    @Query("select i.stock.ticker, max(i.datetime) from TechnicalIndicator i group by i.stock.ticker")
    List<Object[]> findLatestDatetimePerTicker();
}
