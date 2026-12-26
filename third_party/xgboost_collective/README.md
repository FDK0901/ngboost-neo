XGBoost's collective layer (tracker, TCP communicator, event loop, ring
allreduce and allgather, binomial-tree broadcast), from
https://github.com/dmlc/xgboost at 0456e18d3, Apache-2.0 (see LICENSE).

Changes: the CUDA / NCCL variants and the Context / CommGroup layer are left
out; a remote error no longer calls `std::exit`; the tracker's wait can be
interrupted, and it ends its session when a worker reports an error (upstream
waits for the worker to be restarted), which a failing worker reports in one
quick attempt (`RabitComm::ReportFailure`); a tracker on a fixed port sets
`SO_REUSEADDR`; the event loop stops at the first failure (upstream could leave a
caller waiting forever); `RingAllreduce` handles 64-bit elements only. The files
`include/xgboost/{base,logging,global_config,json}.h` and
`src/common/{threading_utils,timer,json_utils}.h` are small replacements written
for ngboost-neo. It is compiled with `xgboost` renamed to `ngb_xgboost`, so it
can share a process with the real library.
