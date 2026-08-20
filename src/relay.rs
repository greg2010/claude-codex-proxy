use std::sync::Mutex;

use axum::{
    body::Body,
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header},
    response::Response,
};
use bytes::Bytes;
use claude_code_proxy::json_error;
use reqwest::Client;
use tracing::error;

const ANTHROPIC_ORIGIN: &str = "https://api.anthropic.com";
const ANTHROPIC_HOST: &str = "api.anthropic.com";

pub(crate) async fn relay(
    client: &Client,
    rate_limits: &Mutex<Option<HeaderMap>>,
    method: Method,
    uri: axum::http::Uri,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let path_and_query = uri
        .path_and_query()
        .map(|value| value.as_str())
        .unwrap_or("/");
    let url = format!("{ANTHROPIC_ORIGIN}{path_and_query}");
    let response = match client
        .request(method, url)
        .headers(relay_headers(&headers))
        .body(body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => {
            error!(%error, "Anthropic relay request failed");
            return json_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Anthropic relay request failed".to_owned(),
            );
        }
    };

    let status = response.status();
    cache_rate_limit_headers(rate_limits, response.headers());
    let headers = response_headers(response.headers());
    response_from_parts(status, headers, Body::from_stream(response.bytes_stream()))
}

fn response_from_parts(status: StatusCode, headers: HeaderMap, body: Body) -> Response {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

fn relay_headers(headers: &HeaderMap) -> HeaderMap {
    let mut filtered = filtered_headers(headers);
    filtered.insert(header::HOST, HeaderValue::from_static(ANTHROPIC_HOST));
    filtered
}

fn cache_rate_limit_headers(cache: &Mutex<Option<HeaderMap>>, headers: &HeaderMap) {
    let mut captured = HeaderMap::new();
    for (name, value) in headers {
        if name.as_str().starts_with("anthropic-ratelimit-") {
            captured.insert(name.clone(), value.clone());
        }
    }
    if captured.is_empty() {
        return;
    }
    match cache.lock() {
        Ok(mut cached) => *cached = Some(captured),
        Err(error) => error!(%error, "rate limit cache mutex poisoned"),
    }
}

// Codex calls consume no Anthropic quota, so replaying the last relayed
// values keeps the client's quota display truthful instead of wiping it.
pub(crate) fn apply_rate_limit_headers(cache: &Mutex<Option<HeaderMap>>, response: &mut Response) {
    let cached = match cache.lock() {
        Ok(cached) => cached,
        Err(error) => {
            error!(%error, "rate limit cache mutex poisoned");
            return;
        }
    };
    if let Some(cached) = cached.as_ref() {
        for (name, value) in cached {
            response.headers_mut().insert(name.clone(), value.clone());
        }
    }
}

fn response_headers(headers: &HeaderMap) -> HeaderMap {
    filtered_headers(headers)
}

fn filtered_headers(headers: &HeaderMap) -> HeaderMap {
    headers
        .iter()
        .filter(|(name, _)| !is_hop_by_hop(name))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rate_limit_header_cache_captures_and_replays() {
        let cache = Mutex::new(None);

        let mut headers = HeaderMap::new();
        headers.insert("content-type", HeaderValue::from_static("application/json"));
        cache_rate_limit_headers(&cache, &headers);
        assert!(
            cache.lock().unwrap().is_none(),
            "no ratelimit headers: cache untouched"
        );

        headers.insert(
            "anthropic-ratelimit-unified-status",
            HeaderValue::from_static("allowed"),
        );
        cache_rate_limit_headers(&cache, &headers);

        let mut response = response_from_parts(StatusCode::OK, HeaderMap::new(), Body::empty());
        apply_rate_limit_headers(&cache, &mut response);
        assert_eq!(
            response
                .headers()
                .get("anthropic-ratelimit-unified-status")
                .unwrap(),
            "allowed"
        );
        assert!(response.headers().get("content-type").is_none());
    }

    #[test]
    fn header_filtering_strips_hop_by_hop_and_preserves_authentication() {
        let mut headers = HeaderMap::new();
        headers.insert("connection", HeaderValue::from_static("keep-alive"));
        headers.insert("keep-alive", HeaderValue::from_static("timeout=5"));
        headers.insert("transfer-encoding", HeaderValue::from_static("chunked"));
        headers.insert("x-api-key", HeaderValue::from_static("anthropic-key"));
        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer subscription-token"),
        );
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        headers.insert("x-custom-header", HeaderValue::from_static("preserved"));

        let filtered = relay_headers(&headers);
        assert!(filtered.get("connection").is_none());
        assert!(filtered.get("keep-alive").is_none());
        assert!(filtered.get("transfer-encoding").is_none());
        assert_eq!(filtered.get("x-api-key").unwrap(), "anthropic-key");
        assert_eq!(
            filtered.get("authorization").unwrap(),
            "Bearer subscription-token"
        );
        assert_eq!(filtered.get("anthropic-version").unwrap(), "2023-06-01");
        assert_eq!(filtered.get("x-custom-header").unwrap(), "preserved");
        assert_eq!(filtered.get(header::HOST).unwrap(), ANTHROPIC_HOST);
    }
}
