#include <gtest/gtest.h>

#include <limits>

// The asan preset must stop at undefined behaviour. UBSan's default is to print
// a report and go on with exit code 0: the test passes and ctest hides the
// report (issue #97).

namespace
{
#if defined(__SANITIZE_ADDRESS__)
    constexpr bool kSanitized = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    constexpr bool kSanitized = true;
#else
    constexpr bool kSanitized = false;
#endif
#else
    constexpr bool kSanitized = false;
#endif

    TEST(SanitizersDeathTest, UndefinedBehaviourStopsTheProgram)
    {
        if (!kSanitized)
        {
            GTEST_SKIP() << "only the asan preset is built with the sanitizers";
        }
        EXPECT_DEATH(
            {
                volatile int value = std::numeric_limits<int>::max();
                value = value + 1;
            },
            "runtime error: signed integer overflow");
    }
} // namespace
