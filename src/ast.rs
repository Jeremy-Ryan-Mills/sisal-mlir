#[derive(Clone, Copy)]
pub(crate) struct Name<'a> {
    pub text: &'a str,
    pub start: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scalar {
    Integer,
    Real,
}

pub(crate) enum TypeSpec<'a> {
    Scalar(Scalar),
    Array(usize, Box<TypeSpec<'a>>),
    Alias(Name<'a>),
}

pub(crate) struct Program<'a> {
    pub aliases: Vec<(Name<'a>, TypeSpec<'a>)>,
    pub functions: Vec<Function<'a>>,
}

pub(crate) struct ParameterGroup<'a> {
    pub names: Vec<Name<'a>>,
    pub ty: TypeSpec<'a>,
}

pub(crate) struct Function<'a> {
    pub name: Name<'a>,
    pub parameters: Vec<ParameterGroup<'a>>,
    pub result: TypeSpec<'a>,
    pub body: Expr<'a>,
}

#[derive(Clone, Copy)]
pub(crate) enum Operator {
    Add,
    Subtract,
    Multiply,
}

pub(crate) struct Expr<'a> {
    pub start: usize,
    pub kind: ExprKind<'a>,
}

pub(crate) enum ExprKind<'a> {
    Number {
        digits: &'a str,
        scalar: Scalar,
        negative: bool,
    },
    Variable(Name<'a>),
    Index(Name<'a>, Box<Expr<'a>>),
    Binary(Box<Expr<'a>>, Operator, Box<Expr<'a>>),
    Let {
        bindings: Vec<(Name<'a>, Expr<'a>)>,
        body: Box<Expr<'a>>,
    },
    For(Box<ForExpr<'a>>),
}

pub(crate) enum LoopReturn {
    Sum,
    Array,
}

pub(crate) struct ForExpr<'a> {
    pub index: Name<'a>,
    pub lower: Expr<'a>,
    pub upper: Expr<'a>,
    pub bindings: Vec<(Name<'a>, Expr<'a>)>,
    pub returns: LoopReturn,
    pub term: Expr<'a>,
}
