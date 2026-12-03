#include <chrono>
#include <iostream>
#include <vector>
#include <utility>
#include <string>
#include <atomic>

template <typename Tdur = std::chrono::milliseconds>
class HighResolutionTimer
{
  using TimePoint = std::chrono::time_point<std::chrono::high_resolution_clock>;
  using Event = std::pair<TimePoint, std::string>;

public:
  /**
   * @brief Clears the events/measurements.
   */
  void clear(){
    m_t.clear();
  }

  /**
   * @brief Records a new event/measurement.
   *
   * @param label Optional label for the event.
   * @param enforceFence Adds an atomic signal fence before and after.
   */
  void event(std::string label = "", bool enforceFence = false){
    if (enforceFence)
      std::atomic_signal_fence(std::memory_order_seq_cst);
    m_t.push_back(std::make_pair(std::chrono::high_resolution_clock::now(), label));
    if (enforceFence)
      std::atomic_signal_fence(std::memory_order_seq_cst);
  }

  /**
   * @brief Convenience method to clear() and then immediately record an event().
   *
   * @param label Optional label for the (first) event.
   * @param enforceFence Adds an atomic signal fence before and after.
   */
  void start(std::string label = "start", bool enforceFence = false){
    clear();
    event(label, enforceFence);
  }

  /**
   * @brief Prints a report of all the durations between events.
   */
  void report(){
    for (int i = 1; i < m_t.size(); ++i){
      printSection(m_t.at(i-1), m_t.at(i));
    }
    printTotal();
  }

  /**
   * @brief Convenience method to add a final event() and then report().
   *
   * @param label Optional label for the (last) event.
   * @param enforceFence Adds an atomic signal fence before and after.
   */
  void stop(std::string label = "end", bool enforceFence = false){
    event(label, enforceFence);
    report();
  }

  /**
   * @brief Returns the recorded timestamps and labels.
   *
   * @return Reference to the recorded measurements.
   */
  const std::vector<Event>& measurements(){
    return m_t;
  }

  /**
   * @brief Returns the elapsed time from the first event to the last.
   *
   * Fewer than two events yields zero. The duration uses the timer unit.
   *
   * @return Elapsed time in Tdur units.
   */
  double elapsed(){
    if (m_t.size() < 2){
      return 0;
    }
    return duration(m_t.front().first, m_t.back().first);
  }

private:
  std::vector<Event> m_t;

  /**
   * @brief Calculates elapsed time in the configured units.
   *
   * @param t1 Start time.
   * @param t2 End time.
   *
   * @return Elapsed time in Tdur units.
   */
  double duration(const TimePoint& t1, const TimePoint &t2){
    using period_t = typename Tdur::period;
    return std::chrono::duration<double, period_t>(t2 - t1).count();
  }

  /** @brief Returns the label for the configured duration units. */
  std::string duration_string();

  /**
   * @brief Prints the elapsed time between two events.
   *
   * @param t1 Start event.
   * @param t2 End event.
   */
  void printSection(const Event& t1, const Event& t2){
    printf("%s -> %s : %f %s\n",
      t1.second.c_str(), t2.second.c_str(),
      duration(t1.first, t2.first),
      duration_string().c_str());
  }

  /** @brief Prints the total elapsed time. */
  void printTotal(){
    printf("Total %f %s\n",
      duration(m_t.front().first, m_t.back().first),
      duration_string().c_str());
  }
};

/** @brief Returns the microseconds unit label. */
template <>
inline std::string HighResolutionTimer<std::chrono::microseconds>::duration_string(){
  return "us";
}
/** @brief Returns the milliseconds unit label. */
template <>
inline std::string HighResolutionTimer<std::chrono::milliseconds>::duration_string(){
  return "ms";
}
/** @brief Returns the seconds unit label. */
template <>
inline std::string HighResolutionTimer<std::chrono::seconds>::duration_string(){
  return "s";
}
