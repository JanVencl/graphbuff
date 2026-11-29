//! HTTP/1.1 responses to the web client (`LOAD CSV` URLs, the MCP bridge, OAuth client
//! metadata): status line, headers, Content-Length and chunked bodies.
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    graphbuff_server::fuzzing::fetch_response(data);
});
