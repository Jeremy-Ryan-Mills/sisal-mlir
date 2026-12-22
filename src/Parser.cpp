#include "Parser.h"
#include "Diagnostic.h"
#include <unordered_set>

namespace sisal {
namespace {
enum class TokenKind { Name, Integer, Real, Keyword, Symbol, End };
struct Token {
  TokenKind kind;
  std::string text;
  size_t start, end;
};

bool letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool digit(char c) { return c >= '0' && c <= '9'; }

class Lexer {
public:
  explicit Lexer(std::string_view source) : source(source) {}
  Token next() {
    while (pos < source.size()) {
      char c = source[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos;
      } else if (c == '%') {
        while (pos < source.size() && source[pos] != '\n' &&
               source[pos] != '\r')
          ++pos;
      } else {
        break;
      }
    }
    size_t start = pos;
    if (pos == source.size())
      return {TokenKind::End, "", pos, pos};
    char c = source[pos++];
    if (letter(c)) {
      while (pos < source.size() &&
             (letter(source[pos]) || digit(source[pos]) || source[pos] == '_'))
        ++pos;
      std::string text(source.substr(start, pos - start));
      for (char &ch : text)
        if (ch >= 'A' && ch <= 'Z')
          ch += 'a' - 'A';
      static const std::unordered_set<std::string> keywords = {
          "type",        "integer",   "real",     "array",  "function",
          "returns",     "end",       "let",      "in",     "for",
          "value",       "of",        "sum",      "at",     "boolean",
          "catenate",    "character", "cross",    "define", "dot",
          "double_real", "else",      "elseif",   "error",  "false",
          "forward",     "global",    "greatest", "if",     "initial",
          "is",          "least",     "left",     "nil",    "null",
          "old",         "otherwise", "product",  "record", "repeat",
          "replace",     "right",     "stream",   "tag",    "tagcase",
          "then",        "tree",      "true",     "union",  "unless",
          "until",       "when",      "while"};
      return {keywords.count(text) ? TokenKind::Keyword : TokenKind::Name, text,
              start, pos};
    }
    if (digit(c)) {
      while (pos < source.size() && digit(source[pos]))
        ++pos;
      bool real = false;
      if (pos < source.size() && source[pos] == '.') {
        real = true;
        ++pos;
        while (pos < source.size() && digit(source[pos]))
          ++pos;
      }
      if (pos < source.size() && (source[pos] == 'e' || source[pos] == 'E')) {
        size_t exponent = pos + 1;
        if (exponent < source.size() &&
            (source[exponent] == '+' || source[exponent] == '-'))
          ++exponent;
        size_t digits = exponent;
        while (exponent < source.size() && digit(source[exponent]))
          ++exponent;
        if (exponent > digits) {
          pos = exponent;
          real = true;
        }
      }
      return {real ? TokenKind::Real : TokenKind::Integer,
              std::string(source.substr(start, pos - start)), start, pos};
    }
    if (std::string_view("()[],:;=+-*/<>~").find(c) == std::string_view::npos)
      throw Diagnostic(start, "invalid character");
    if ((c == ':' || c == '<' || c == '>' || c == '~') && pos < source.size() &&
        source[pos] == '=')
      ++pos;
    return {TokenKind::Symbol, std::string(source.substr(start, pos - start)),
            start, pos};
  }

private:
  std::string_view source;
  size_t pos = 0;
};

class Parser {
public:
  explicit Parser(std::string_view source)
      : source(source), lexer(source), token(lexer.next()) {}
  Program program() {
    Program result;
    while (take("type")) {
      Name alias = name();
      expect("=");
      TypeSpec spec = type();
      expect(";");
      result.aliases.emplace_back(std::move(alias), std::move(spec));
    }
    while (take("forward"))
      result.forwards.push_back(header());
    do {
      result.functions.push_back(function());
    } while (token.kind != TokenKind::End);
    return result;
  }

private:
  std::string_view source;
  Lexer lexer;
  Token token;

  void advance() { token = lexer.next(); }
  bool take(std::string_view text) {
    if (token.text != text)
      return false;
    advance();
    return true;
  }
  [[noreturn]] void unexpected(std::string_view expected) const {
    std::string message = token.kind == TokenKind::End
                              ? "unexpected end of file"
                              : "unexpected '" +
                                    std::string(source.substr(
                                        token.start, token.end - token.start)) +
                                    "'";
    throw Diagnostic(token.start,
                     message + ", expected " + std::string(expected));
  }
  void expect(std::string_view text) {
    if (!take(text))
      unexpected(text);
  }
  Name name() {
    if (token.kind != TokenKind::Name)
      unexpected("identifier");
    if (token.text.size() > 31)
      throw Diagnostic(token.start,
                       "this subset supports identifiers up to 31 characters");
    Name result{token.text, token.start};
    advance();
    return result;
  }
  TypeSpec type() {
    size_t start = token.start;
    if (take("integer"))
      return {start, Scalar::Integer};
    if (take("real"))
      return {start, Scalar::Real};
    if (take("boolean"))
      return {start, Scalar::Boolean};
    if (take("array")) {
      expect("[");
      auto element = std::make_unique<TypeSpec>(type());
      expect("]");
      return {start, std::move(element)};
    }
    return {start, name()};
  }
  FunctionHeader header() {
    expect("function");
    Name fn = name();
    expect("(");
    std::vector<ParameterGroup> parameters;
    if (token.text != "returns") {
      do {
        std::vector<Name> names;
        names.push_back(name());
        while (take(","))
          names.push_back(name());
        expect(":");
        parameters.push_back({std::move(names), type()});
      } while (take(";"));
    }
    expect("returns");
    TypeSpec result = type();
    expect(")");
    return {std::move(fn), std::move(parameters), std::move(result)};
  }
  Function function() {
    auto declaration = header();
    auto body = expression();
    expect("end");
    expect("function");
    return {std::move(declaration), std::move(body)};
  }
  std::vector<Binding> bindings(bool required) {
    std::vector<Binding> result;
    if (!required && token.text == "returns")
      return result;
    do {
      Name local = name();
      expect(":=");
      result.push_back({std::move(local), expression()});
      if (!take(";"))
        break;
    } while (token.text != "in" && token.text != "returns");
    return result;
  }
  ExprPtr expression() {
    auto left = sum();
    Comparison op;
    if (take("="))
      op = Comparison::Equal;
    else if (take("~="))
      op = Comparison::NotEqual;
    else if (take("<"))
      op = Comparison::Less;
    else if (take("<="))
      op = Comparison::LessEqual;
    else if (take(">"))
      op = Comparison::Greater;
    else if (take(">="))
      op = Comparison::GreaterEqual;
    else
      return left;
    size_t start = left->start;
    return std::make_unique<Expr>(
        Expr{start, Compare{std::move(left), op, sum()}});
  }
  ExprPtr sum() {
    auto left = product();
    while (token.text == "+" || token.text == "-") {
      Operator op = token.text == "+" ? Operator::Add : Operator::Subtract;
      advance();
      size_t start = left->start;
      left = std::make_unique<Expr>(
          Expr{start, Binary{std::move(left), op, product()}});
    }
    return left;
  }
  ExprPtr product() {
    auto left = unary();
    while (token.text == "*" || token.text == "/") {
      Operator op = token.text == "*" ? Operator::Multiply : Operator::Divide;
      advance();
      size_t start = left->start;
      left = std::make_unique<Expr>(
          Expr{start, Binary{std::move(left), op, unary()}});
    }
    return left;
  }
  ExprPtr unary() {
    size_t start = token.start;
    if (take("~"))
      return std::make_unique<Expr>(
          Expr{start, Unary{UnaryOperator::Not, unary()}});
    if (take("-")) {
      // Keep the signed literal intact so -2147483648 is representable even
      // though its positive magnitude is outside i32.
      if (token.kind == TokenKind::Integer || token.kind == TokenKind::Real)
        return number(start, true);
      return std::make_unique<Expr>(
          Expr{start, Unary{UnaryOperator::Negate, unary()}});
    }
    return atom();
  }
  ExprPtr number(size_t start, bool negative) {
    Number value{token.text,
                 token.kind == TokenKind::Integer ? Scalar::Integer
                                                  : Scalar::Real,
                 negative};
    advance();
    return std::make_unique<Expr>(Expr{start, std::move(value)});
  }
  ExprPtr conditional(size_t start) {
    auto condition = expression();
    expect("then");
    auto thenBranch = expression();
    ExprPtr elseBranch;
    if (token.text == "elseif") {
      size_t next = token.start;
      advance();
      elseBranch = conditional(next);
    } else {
      expect("else");
      elseBranch = expression();
      expect("end");
      expect("if");
    }
    return std::make_unique<Expr>(
        Expr{start, Conditional{std::move(condition), std::move(thenBranch),
                                std::move(elseBranch)}});
  }
  ExprPtr atom() {
    size_t start = token.start;
    if (take("if"))
      return conditional(start);
    if (take("true"))
      return std::make_unique<Expr>(Expr{start, true});
    if (take("false"))
      return std::make_unique<Expr>(Expr{start, false});
    if (take("(")) {
      auto result = expression();
      expect(")");
      return result;
    }
    if (take("let")) {
      auto locals = bindings(true);
      expect("in");
      auto body = expression();
      expect("end");
      expect("let");
      return std::make_unique<Expr>(
          Expr{start, Let{std::move(locals), std::move(body)}});
    }
    if (take("for")) {
      Name index = name();
      expect("in");
      auto lower = expression();
      expect(",");
      auto upper = expression();
      auto locals = bindings(false);
      expect("returns");
      LoopReturn returns;
      if (take("array")) {
        expect("of");
        returns = LoopReturn::Array;
      } else {
        expect("value");
        expect("of");
        if (take("sum"))
          returns = LoopReturn::Sum;
        else if (take("greatest"))
          returns = LoopReturn::Greatest;
        else if (take("least"))
          returns = LoopReturn::Least;
        else
          unexpected("'sum', 'greatest' or 'least'");
      }
      auto term = expression();
      expect("end");
      expect("for");
      return std::make_unique<Expr>(
          Expr{start, For{std::move(index), std::move(lower), std::move(upper),
                          std::move(locals), returns, std::move(term)}});
    }
    if (token.kind == TokenKind::Name) {
      Name variable = name();
      if (take("(")) {
        std::vector<ExprPtr> arguments;
        if (token.text != ")") {
          do {
            arguments.push_back(expression());
          } while (take(","));
        }
        expect(")");
        return std::make_unique<Expr>(
            Expr{start, Call{std::move(variable), std::move(arguments)}});
      }
      if (take("[")) {
        auto index = expression();
        expect("]");
        return std::make_unique<Expr>(
            Expr{start, Index{std::move(variable), std::move(index)}});
      }
      return std::make_unique<Expr>(Expr{start, std::move(variable)});
    }
    if (token.kind != TokenKind::Integer && token.kind != TokenKind::Real)
      unexpected("expression");
    return number(start, false);
  }
};
} // namespace

Program parse(std::string_view source) { return Parser(source).program(); }
} // namespace sisal
