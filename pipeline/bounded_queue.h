#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <utility>

// 线程安全有界阻塞队列
// - push 队列满时阻塞（背压）
// - pop  队列空时阻塞
// - try_* 非阻塞版本
// - stop() 唤醒所有等待者
template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t cap) : cap_(cap), stopped_(false) {}

    // 阻塞入队，队列满则等待
    void push(T item) {
        std::unique_lock<std::mutex> lock(mtx_);
        not_full_.wait(lock, [this] { return stopped_ || q_.size() < cap_; });
        if (stopped_) return;
        q_.push(std::move(item));
        not_empty_.notify_one();
    }

    // 非阻塞入队，队列满返回 false
    bool try_push(T item) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (stopped_ || q_.size() >= cap_) return false;
        q_.push(std::move(item));
        not_empty_.notify_one();
        return true;
    }

    // 阻塞出队
    T pop() {
        std::unique_lock<std::mutex> lock(mtx_);
        not_empty_.wait(lock, [this] { return stopped_ || !q_.empty(); });
        if (stopped_ && q_.empty()) return T{};
        T item = std::move(q_.front());
        q_.pop();
        not_full_.notify_one();
        return item;
    }

    // 非阻塞出队
    bool try_pop(T& item) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (q_.empty()) return false;
        item = std::move(q_.front());
        q_.pop();
        not_full_.notify_one();
        return true;
    }

    // 带超时的出队
    bool pop_timeout(T& item, int timeout_ms) {
        std::unique_lock<std::mutex> lock(mtx_);
        bool ok = not_empty_.wait_for(lock,
            std::chrono::milliseconds(timeout_ms),
            [this] { return stopped_ || !q_.empty(); });
        if (!ok || (stopped_ && q_.empty())) return false;
        item = std::move(q_.front());
        q_.pop();
        not_full_.notify_one();
        return true;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return q_.size();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return q_.empty();
    }

    // 停止队列，唤醒所有等待的线程
    void stop() {
        std::lock_guard<std::mutex> lock(mtx_);
        stopped_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mtx_);
        while (!q_.empty()) q_.pop();
        not_full_.notify_all();
    }

private:
    size_t cap_;
    std::queue<T> q_;
    mutable std::mutex mtx_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    bool stopped_;
};
