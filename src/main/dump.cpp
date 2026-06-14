#include <iostream>
#include <memory>
#include <string>
#include "ToyScanner.h"
#include "ToyTokenType.h"
#include "ToyTokenScanner.h"
#include "ToyParser.h"
#include "ToyTerminalNode.h"
#include "ToyNonterminalNode.h"
#include "builder/ToyNodeBuilder.h"
#include "ast/AST.h"

using namespace std;
using namespace toy;

static string toAscii(const u32string& s) {
    string r;
    for (char32_t c : s) r.push_back(static_cast<char>(c));
    return r;
}

class AstPrinter : public ToyAstVisitor,
                   public enable_shared_from_this<AstPrinter> {
public:
    int depth = 0;
    void ind() { for (int i = 0; i < depth; i++) cout << "  "; }

    void visitModuleAST(shared_ptr<ModuleAST> n) override {
        ind(); cout << "Module" << endl; depth++;
        for (auto& f : *n->functions) f->accept(shared_from_this());
        depth--;
    }

    void visitFunctionAST(shared_ptr<FunctionAST> n) override {
        ind(); cout << "Function '" << n->proto->name << "' args=[";
        for (size_t i = 0; i < n->proto->args.size(); i++) {
            if (i) cout << ", ";
            cout << n->proto->args[i];
        }
        cout << "]" << endl;
        depth++;
        for (auto& e : *n->body) e->accept(shared_from_this());
        depth--;
    }

    void visitNumberExpr(shared_ptr<NumberExpr> n) override {
        ind(); cout << "Number " << n->value << endl;
    }

    void visitLiteralExpr(shared_ptr<LiteralExpr> n) override {
        ind(); cout << "Literal <";
        for (size_t i = 0; i < n->dims.size(); i++) {
            if (i) cout << ", ";
            cout << n->dims[i];
        }
        cout << ">" << endl;
        depth++;
        for (auto& v : n->values) v->accept(shared_from_this());
        depth--;
    }

    void visitVarRef(shared_ptr<VarRef> n) override {
        ind(); cout << "VarRef '" << n->name << "'" << endl;
    }

    void visitBinaryExpr(shared_ptr<BinaryExpr> n) override {
        ind(); cout << "BinOp '" << n->op << "'" << endl;
        depth++;
        n->lhs->accept(shared_from_this());
        n->rhs->accept(shared_from_this());
        depth--;
    }

    void visitCallExpr(shared_ptr<CallExpr> n) override {
        ind(); cout << "Call '" << n->callee << "' args=" << n->args->size() << endl;
        depth++;
        for (auto& a : *n->args) a->accept(shared_from_this());
        depth--;
    }

    void visitPrintExpr(shared_ptr<PrintExpr> n) override {
        ind(); cout << "Print" << endl;
        if (n->arg) { depth++; n->arg->accept(shared_from_this()); depth--; }
    }

    void visitVarDeclExpr(shared_ptr<VarDeclExpr> n) override {
        ind(); cout << "VarDecl '" << n->name << "'";
        if (!n->shape.empty()) {
            cout << " <";
            for (size_t i = 0; i < n->shape.size(); i++) {
                if (i) cout << ", ";
                cout << n->shape[i];
            }
            cout << ">";
        }
        cout << endl;
        if (n->init) { depth++; n->init->accept(shared_from_this()); depth--; }
    }

    void visitReturnExpr(shared_ptr<ReturnExpr> n) override {
        ind(); cout << "Return" << endl;
        if (n->value) { depth++; n->value->accept(shared_from_this()); depth--; }
    }
};

int main(int argc, char* argv[]) {
    if (argc < 2) {
        cerr << "Usage: dump <file.toy>" << endl;
        return 1;
    }
    string path = argv[1];

    try {
        auto scanner = make_shared<ToyScanner>(path);
        auto tokenScanner = make_shared<ToyTokenScanner>(scanner);
        ToyParser parser(tokenScanner);
        auto root = parser.parse();

        auto nodeBuilder = make_shared<builder::ToyNodeBuilder>();
        root->accept(nodeBuilder);
        auto module = nodeBuilder->getResult();

        cout << "=== AST ===" << endl;
        auto printer = make_shared<AstPrinter>();
        module->accept(printer);

        return 0;
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }
}
