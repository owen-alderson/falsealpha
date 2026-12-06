#include <catch2/catch_test_macros.hpp>

#include "falsealpha/expr.hpp"

using namespace fa;

TEST_CASE("op table is indexed by the Op enum") {
    for (std::size_t i = 0; i < op_table().size(); ++i)
        REQUIRE(static_cast<std::size_t>(op_table()[i].op) == i);
}

TEST_CASE("parse and print round-trip") {
    for (const char* s : {
             "rank(ts_delta(close, 5))",
             "-rank(close)",
             "(-1 * ts_corr(rank(volume), rank(close), 10))",
             "decay_linear((close - ts_mean(close, 20)), 5)",
             "ts_argmax(close, 7)",
         }) {
        Node n = parse(s);
        std::string once = to_string(n);
        REQUIRE(to_string(parse(once)) == once);
    }
}

TEST_CASE("commutative operands are canonicalised") {
    REQUIRE(to_string(parse("close + volume")) == to_string(parse("volume + close")));
    REQUIRE(to_string(parse("ts_corr(close, volume, 5)")) == to_string(parse("ts_corr(volume, close, 5)")));
    REQUIRE(to_string(parse("close - volume")) != to_string(parse("volume - close")));
}

TEST_CASE("precedence and unary minus") {
    REQUIRE(to_string(parse("close + volume * 2")) == "((2 * volume) + close)");
    REQUIRE(to_string(parse("-3")) == "-3");
    REQUIRE(to_string(parse("-close")) == "-close");
}

TEST_CASE("size and depth") {
    Node n = parse("rank(ts_delta(close, 5)) * volume");
    REQUIRE(n.size() == 5);
    REQUIRE(n.depth() == 4);
}

TEST_CASE("bad formulas are rejected") {
    for (const char* s : {"rank(", "nope(close)", "ts_mean(close)", "ts_mean(close, 2.5)",
                          "ts_corr(close, volume, 2)", "close +", "close close"})
        REQUIRE_THROWS_AS(parse(s), std::invalid_argument);
}

TEST_CASE("huge formulas are rejected instead of overflowing the stack") {
    const std::size_t n = 100000;
    auto repeat = [](const std::string& part, std::size_t times) {
        std::string out;
        for (std::size_t i = 0; i < times; ++i) out += part;
        return out;
    };
    for (const std::string& s : {repeat("(", n) + "close" + repeat(")", n), repeat("-", n) + "close",
                                 repeat("rank(", n) + "close" + repeat(")", n), "close" + repeat(" + close", n)})
        REQUIRE_THROWS_AS(parse(s), std::invalid_argument);
}

TEST_CASE("formulas within the limits parse, and their canonical text parses back") {
    std::string nested = "close", chain = "close", wide = "close";
    for (int i = 0; i < 900; ++i) nested = "(" + nested + ")";
    for (int i = 1; i < kMaxDepth; ++i) chain += " + close";  // tree depth exactly kMaxDepth
    for (int i = 0; i < 12; ++i) wide = "(" + wide + " * " + wide + ")";  // 8,191 nodes, depth 13
    REQUIRE(parse(nested).size() == 1);
    REQUIRE(parse(wide).size() == 8191);
    for (const std::string& f : {chain, wide}) {
        const std::string canonical = to_string(parse(f));
        REQUIRE(to_string(parse(canonical)) == canonical);
    }
    REQUIRE_THROWS_AS(parse(chain + " + close"), std::invalid_argument);  // one level too deep
}

TEST_CASE("a long formula in an error message is cut on a character boundary") {
    const std::string f = "close + " + std::string(191, 'x') + "\xC3\xA9";  // the 2-byte \u00e9 straddles byte 200
    try {
        parse(f);
        FAIL("expected a parse error");
    } catch (const std::invalid_argument& e) {
        REQUIRE(std::string(e.what()).find("\xC3...") == std::string::npos);
    }
}

TEST_CASE("constants print exactly, so distinct formulas never share a ledger key") {
    REQUIRE(to_string(parse("close * 1.00000000001")) != to_string(parse("close * 1.00000000002")));
    REQUIRE(to_string(parse("close * 0.1")) == "(0.1 * close)");
    REQUIRE(to_string(parse("close + 0.001")) == "(0.001 + close)");
}

TEST_CASE("field names must survive a round trip through the parser") {
    REQUIRE(valid_field_name("close"));
    REQUIRE(valid_field_name("_x1"));
    REQUIRE_FALSE(valid_field_name("1d_ret"));
    REQUIRE_FALSE(valid_field_name("quote-volume"));
    REQUIRE_FALSE(valid_field_name("rank"));  // an operator name
    REQUIRE_FALSE(valid_field_name(""));
}
