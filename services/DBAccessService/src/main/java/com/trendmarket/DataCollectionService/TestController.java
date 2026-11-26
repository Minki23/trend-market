package com.trendmarket.DataCollectionService;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
public class TestController {

    @GetMapping("/health")
    public String hello(){
        return "Hello World";
    }
}
