//! A tiny calculator for number fields (as in Krita): type `1024*2`, `4096/2`, `(800+224)*2`.
//!
//! Supported: `+ - * /` (also `×` and `÷`), parentheses, unary minus, decimals (`.` or `,`).
//! A text that starts with `*`, `/`, `×`, `÷` or `+` works on the number that is there now:
//! `*2` doubles it, `/2` halves it, `+64` adds 64.
//! Anything else (letters, a dangling operator, division by zero) is not a number: `None`.

/// The value of `text`, or `None` if it is not an expression.
pub fn eval(text: &str) -> Option<f64> {
    let src: Vec<char> = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c {
            '×' => '*',
            '÷' => '/',
            '−' | '–' => '-',
            ',' => '.',
            c => c,
        })
        .collect();
    let mut p = Parser { src: &src, at: 0 };
    let v = p.expr()?;
    (p.at == src.len() && v.is_finite()).then_some(v)
}

/// Like `eval`, but a text that starts with `*`, `/` or `+` is applied to `current`.
pub fn eval_from(text: &str, current: f64) -> Option<f64> {
    let t = text.trim();
    if t.starts_with(['*', '/', '×', '÷', '+']) {
        eval(&format!("({current}){t}"))
    } else {
        eval(t)
    }
}

struct Parser<'a> {
    src: &'a [char],
    at: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.src.get(self.at).copied()
    }

    /// term (('+' | '-') term)*
    fn expr(&mut self) -> Option<f64> {
        let mut v = self.term()?;
        while let Some(op @ ('+' | '-')) = self.peek() {
            self.at += 1;
            let r = self.term()?;
            v = if op == '+' { v + r } else { v - r };
        }
        Some(v)
    }

    /// unary (('*' | '/') unary)*
    fn term(&mut self) -> Option<f64> {
        let mut v = self.unary()?;
        while let Some(op @ ('*' | '/')) = self.peek() {
            self.at += 1;
            let r = self.unary()?;
            v = if op == '*' { v * r } else { v / r };
        }
        Some(v)
    }

    fn unary(&mut self) -> Option<f64> {
        match self.peek()? {
            '-' => {
                self.at += 1;
                Some(-self.unary()?)
            }
            '+' => {
                self.at += 1;
                self.unary()
            }
            _ => self.primary(),
        }
    }

    fn primary(&mut self) -> Option<f64> {
        if self.peek()? == '(' {
            self.at += 1;
            let v = self.expr()?;
            if self.peek()? != ')' {
                return None;
            }
            self.at += 1;
            return Some(v);
        }
        let start = self.at;
        while matches!(self.peek(), Some(c) if c.is_ascii_digit() || c == '.') {
            self.at += 1;
        }
        let s: String = self.src[start..self.at].iter().collect();
        s.parse().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_with_the_usual_precedence() {
        assert_eq!(eval("2+3*4"), Some(14.0));
        assert_eq!(eval("(2+3)*4"), Some(20.0));
        assert_eq!(eval("1024*2"), Some(2048.0));
        assert_eq!(eval("1080/2"), Some(540.0));
        assert_eq!(eval("10/4"), Some(2.5));
        assert_eq!(eval("8-3-2"), Some(3.0)); // left to right
        assert_eq!(eval("100/10/5"), Some(2.0));
        assert_eq!(eval(" 3 × 4 "), Some(12.0));
        assert_eq!(eval("9 ÷ 3"), Some(3.0));
        assert_eq!(eval("1,5*2"), Some(3.0));
        assert_eq!(eval("42"), Some(42.0));
    }

    #[test]
    fn signs() {
        assert_eq!(eval("-3+5"), Some(2.0));
        assert_eq!(eval("2*-3"), Some(-6.0));
        assert_eq!(eval("--4"), Some(4.0));
        assert_eq!(eval("+7"), Some(7.0));
        assert_eq!(eval("-(2+3)"), Some(-5.0));
    }

    #[test]
    fn what_is_not_a_number() {
        for bad in ["", "abc", "2+", "*3", "(2", "2)", "1/0", "1..2", "0/0", "."] {
            assert_eq!(eval(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn a_leading_operator_works_on_the_current_value() {
        assert_eq!(eval_from("*2", 1024.0), Some(2048.0));
        assert_eq!(eval_from("/2", 1000.0), Some(500.0));
        assert_eq!(eval_from("+24", 100.0), Some(124.0));
        assert_eq!(eval_from("×1.5", 100.0), Some(150.0));
        assert_eq!(eval_from("12*2", 100.0), Some(24.0)); // a full expression ignores it
        assert_eq!(eval_from("-30", 100.0), Some(-30.0)); // a leading minus is just a negative number
        assert_eq!(eval_from("*", 100.0), None);
    }
}
