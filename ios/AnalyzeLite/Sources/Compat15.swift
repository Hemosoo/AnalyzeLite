// Lets the same sources build with Xcode 15.3/15.4 (Swift 5.10, macOS 14) against mlx-swift-examples 2.25.4, the oldest
// MLX stack with SmolVLM2 (project-xcode15.yml). With mlx-swift-lm (project.yml, Xcode 16.3+) this file is
// empty. It adds, for the old stack only, the few calls VideoQA.swift uses that the old stack names
// differently or lacks: Memory, ModelContainer.perform(nonSendable:), Tokenizer.decode(tokenIds:), and a
// KV cache that can be copied and trimmed (prompt reuse for follow-ups, multi-token option scoring).

#if !canImport(MLXHuggingFace)
import MLX
import MLXLMCommon
import Tokenizers

/// mlx-swift 0.25 keeps these under GPU.
enum Memory {
    static var cacheLimit: Int {
        get { GPU.cacheLimit }
        set { GPU.set(cacheLimit: newValue) }
    }

    /// Setting it (to anything) resets the peak counter, as `Memory.peakMemory = 0` does in mlx-swift 0.31.
    static var peakMemory: Int {
        get { GPU.peakMemory }
        set { GPU.resetPeakMemory() }
    }
}

extension ModelContainer {
    func perform<V, R>(
        nonSendable values: V, _ action: @Sendable (ModelContext, V) async throws -> R
    ) async rethrows -> R {
        try await perform(values: values, action)
    }
}

extension Tokenizer {
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }
}

/// A KV cache that can be copied and trimmed. It never writes into its arrays in place (each update
/// concatenates and replaces them), so copies can share arrays safely.
final class CopyableKVCache: KVCache, Evaluatable {
    var keys: MLXArray?
    var values: MLXArray?
    var offset = 0
    let maxSize: Int? = nil

    func innerState() -> [MLXArray] { [keys, values].compactMap { $0 } }

    func update(keys k: MLXArray, values v: MLXArray) -> (MLXArray, MLXArray) {
        if let keys, let values {
            self.keys = concatenated([keys, k], axis: 2)
            self.values = concatenated([values, v], axis: 2)
        } else {
            keys = k
            values = v
        }
        offset = keys!.dim(2)
        return (keys!, values!)
    }

    func clone() -> CopyableKVCache {
        let c = CopyableKVCache()
        c.keys = keys
        c.values = values
        c.offset = offset
        return c
    }

    func trimmed(_ n: Int) -> Int {
        let n = min(offset, n)
        guard n > 0, let keys, let values else { return 0 }
        offset -= n
        self.keys = keys[.ellipsis, ..<offset, 0...]
        self.values = values[.ellipsis, ..<offset, 0...]
        return n
    }
}

extension KVCache {
    /// A copy that later updates to either cache don't affect. The model's own cache (KVCacheSimple) writes
    /// into its buffers in place, so its filled part is sliced out into a new CopyableKVCache.
    func copy() -> any KVCache {
        if let c = self as? CopyableKVCache { return c.clone() }
        let c = CopyableKVCache()
        let s = innerState()  // KVCacheSimple: its key and value buffers, filled up to `offset`
        if s.count == 2, offset > 0 {
            c.keys = s[0][.ellipsis, ..<offset, 0...]
            c.values = s[1][.ellipsis, ..<offset, 0...]
            c.offset = offset
        }
        return c
    }

    /// Drop the last `n` positions. Only copies (CopyableKVCache) are ever trimmed in VideoQA.swift.
    func trim(_ n: Int) -> Int {
        (self as? CopyableKVCache)?.trimmed(n) ?? 0
    }
}
#endif
