ARG BASE_IMAGE=vllm/vllm-openai-rocm@sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7
FROM ${BASE_IMAGE}
LABEL mi300x.vllm.base="sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7" \
      mi300x.aiter.adjustment="gfx942-tp8-sharded-fp8-prefill-indexer-native-qr" \
      org.opencontainers.image.base.digest="sha256:4ddadc9b1b7b1b9330e87424931382394d288375b870522cf1cf39ee06a07da7" \
      mi300x.reference.triton-base="sha256:73a952e9131fa1fbdaa8a1b17b6726bcc17d11d86c1deb16554f663cccf51597" \
      mi300x.reference.image="sha256:58d9b9ee7c06da20c416788be70f924aa9da776e2f5ecf0ae008df9e5c2ee817" \
      org.opencontainers.image.revision="native-hip-quickreduce-f960971caf92"
COPY patch-triton-prefill.py patch-sharded-indexer.py quick_all_reduce.py /tmp/glm53-tp8/
RUN cd /usr/local/lib/python3.12/dist-packages \
    && printf '%s\n' \
        'eb88c468d78fbee494ca50912f2d5656c502f5d4d25cf3f96d8b9e7de256f9bb  vllm/v1/attention/ops/rocm_aiter_mla_sparse.py' \
        'cd5d38aaff6f2504041028675e87dd2ab58241ab5ead839df5568076ea20486f  vllm/distributed/device_communicators/quick_all_reduce.py' \
       | sha256sum -c - \
    && python3 -B /tmp/glm53-tp8/patch-triton-prefill.py \
    && cp /tmp/glm53-tp8/quick_all_reduce.py vllm/distributed/device_communicators/quick_all_reduce.py \
    && python3 -B /tmp/glm53-tp8/patch-sharded-indexer.py \
    && printf '%s\n' \
        'd239a8bc2b49f363a317aa628df4e27ad2e8856df26582c7abe6d0a3956aba7e  vllm/v1/attention/ops/rocm_aiter_mla_sparse.py' \
        'f960971caf92c3902c0b38cae2e97eaeece8627eda2eafccf40e8e98981b1ce5  vllm/distributed/device_communicators/quick_all_reduce.py' \
        'e7e312b4d08836da32bf399f3987f140a3de9b1fd15f14e00eb1c3160066e6fe  vllm/models/deepseek_v32/amd/rocm.py' \
       | sha256sum -c -
