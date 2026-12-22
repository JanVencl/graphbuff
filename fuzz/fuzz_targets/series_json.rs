//! JSON text read by `ts.fromJson`, and the series written by `ts.toJson` and read back.
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    graphbuff::fuzzing::series_json(data);
});
