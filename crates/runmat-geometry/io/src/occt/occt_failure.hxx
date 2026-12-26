#pragma once

#include <Standard_Failure.hxx>

#include <exception>

// OCCT's own exceptions do not derive from std::exception, so the bridge would let them end the
// program. Every fallible bridge function reports them as an ordinary error instead.
namespace rust {
namespace behavior {

template <typename Try, typename Fail>
static void trycatch(Try&& func, Fail&& fail) noexcept try {
  func();
} catch (const std::exception& error) {
  fail(error.what());
} catch (const Standard_Failure& error) {
  const char* message = error.GetMessageString();
  fail(message != nullptr && *message != '\0' ? message : error.DynamicType()->Name());
}

} // namespace behavior
} // namespace rust
